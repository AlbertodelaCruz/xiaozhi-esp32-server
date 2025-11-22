import os
import sys
import copy
import json
import uuid
import time
import queue
import asyncio
import threading
import traceback
import subprocess
import websockets

from core.utils.util import (
    extract_json_from_string,
    check_vad_update,
    check_asr_update,
    filter_sensitive_info,
)
from typing import Dict, Any
from collections import deque
from core.utils.modules_initialize import (
    initialize_modules,
    initialize_tts,
    initialize_asr,
)
from core.handle.reportHandle import report
from core.providers.tts.default import DefaultTTS
from concurrent.futures import ThreadPoolExecutor
from core.utils.dialogue import Message, Dialogue
from core.providers.asr.dto.dto import InterfaceType
from core.handle.textHandle import handleTextMessage
from core.providers.tools.unified_tool_handler import UnifiedToolHandler
from plugins_func.loadplugins import auto_import_modules
from plugins_func.register import Action
from core.auth import AuthenticationError
from config.config_loader import get_private_config_from_api
from core.providers.tts.dto.dto import ContentType, TTSMessageDTO, SentenceType
from config.logger import setup_logging, build_module_string, create_connection_logger
from config.manage_api_client import DeviceNotFoundException, DeviceBindException
from core.utils.prompt_manager import PromptManager
from core.utils.voiceprint_provider import VoiceprintProvider
from core.utils import textUtils

TAG = __name__

auto_import_modules("plugins_func.functions")


class TTSException(RuntimeError):
    pass


class ConnectionHandler:
    def __init__(
        self,
        config: Dict[str, Any],
        _vad,
        _asr,
        _llm,
        _memory,
        _intent,
        server=None,
    ):
        self.common_config = config
        self.config = copy.deepcopy(config)
        self.session_id = str(uuid.uuid4())
        self.logger = setup_logging()
        self.server = server  # 保存server实例的引用

        self.need_bind = False
        self.bind_code = None
        self.read_config_from_api = self.config.get("read_config_from_api", False)

        self.websocket = None
        self.headers = None
        self.device_id = None
        self.client_ip = None
        self.prompt = None
        self.welcome_msg = None
        self.max_output_size = 0
        self.chat_history_conf = 0
        self.audio_format = "opus"

        # 客户端状态相关
        self.client_abort = False
        self.client_is_speaking = False
        self.client_listen_mode = "auto"

        # 线程任务相关
        self.loop = asyncio.get_event_loop()
        self.stop_event = threading.Event()
        self.executor = ThreadPoolExecutor(max_workers=5)

        # 添加上报线程池
        self.report_queue = queue.Queue()
        self.report_thread = None
        # 未来可以通过修改此处，调节asr的上报和tts的上报，目前默认都开启
        self.report_asr_enable = self.read_config_from_api
        self.report_tts_enable = self.read_config_from_api

        # 依赖的组件
        self.vad = None
        self.asr = None
        self.tts = None
        self._asr = _asr
        self._vad = _vad
        self.llm = _llm
        self.memory = _memory
        self.intent = _intent

        # Gestionar reconocimiento de huella de voz de forma independiente para cada conexión
        self.voiceprint_provider = None

        # Variables relacionadas con VAD
        self.client_audio_buffer = bytearray()
        self.client_have_voice = False
        self.client_voice_window = deque(maxlen=5)
        self.last_activity_time = 0.0  # Marca de tiempo de actividad unificada (milisegundos)
        self.client_voice_stop = False
        self.last_is_voice = False

        # Variables relacionadas con ASR
        # Como en el despliegue real se puede usar ASR local público, no se pueden exponer variables a ASR público
        # Por lo tanto, las variables relacionadas con ASR deben definirse aquí, son variables privadas de connection
        self.asr_audio = []
        self.asr_audio_queue = queue.Queue()

        # Variables relacionadas con LLM
        self.llm_finish_task = True
        self.dialogue = Dialogue()

        # Variables relacionadas con TTS
        self.sentence_id = None
        # Manejar respuesta TTS sin texto de retorno
        self.tts_MessageText = ""

        # Variables relacionadas con IOT
        self.iot_descriptors = {}
        self.func_handler = None

        self.cmd_exit = self.config["exit_commands"]

        # Si cerrar conexión después de terminar chat
        self.close_after_chat = False
        self.load_function_plugin = False
        self.intent_type = "nointent"

        self.timeout_seconds = (
            int(self.config.get("close_connection_no_voice_time", 120)) + 60
        )  # Agregar 60 segundos al primer nivel de cierre original, para realizar segundo nivel de cierre
        self.timeout_task = None

        # {"mcp":true} indica que la función MCP está habilitada
        self.features = None

        # Marcar si la conexión proviene de MQTT
        self.conn_from_mqtt_gateway = False

        # Inicializar gestor de prompts
        self.prompt_manager = PromptManager(config, self.logger)

    async def handle_connection(self, ws):
        try:
            # Obtener y validar headers
            self.headers = dict(ws.request.headers)
            real_ip = self.headers.get("x-real-ip") or self.headers.get(
                "x-forwarded-for"
            )
            if real_ip:
                self.client_ip = real_ip.split(",")[0].strip()
            else:
                self.client_ip = ws.remote_address[0]
            self.logger.bind(tag=TAG).info(
                f"{self.client_ip} conn - Headers: {self.headers}"
            )

            self.device_id = self.headers.get("device-id", None)

            # Autenticación aprobada, continuar procesamiento
            self.websocket = ws

            # Verificar si proviene de conexión MQTT
            request_path = ws.request.path
            self.conn_from_mqtt_gateway = request_path.endswith("?from=mqtt_gateway")
            if self.conn_from_mqtt_gateway:
                self.logger.bind(tag=TAG).info("Conexión desde: Gateway MQTT")

            # Inicializar marca de tiempo de actividad
            self.last_activity_time = time.time() * 1000

            # Iniciar tarea de verificación de timeout
            self.timeout_task = asyncio.create_task(self._check_timeout())

            self.welcome_msg = self.config["xiaozhi"]
            self.welcome_msg["session_id"] = self.session_id

            # Obtener configuración diferenciada
            self._initialize_private_config()
            # Inicialización asíncrona
            self.executor.submit(self._initialize_components)

            try:
                async for message in self.websocket:
                    await self._route_message(message)
            except websockets.exceptions.ConnectionClosed:
                self.logger.bind(tag=TAG).info("Cliente desconectado")

        except AuthenticationError as e:
            self.logger.bind(tag=TAG).error(f"Autenticación fallida: {str(e)}")
            return
        except Exception as e:
            stack_trace = traceback.format_exc()
            self.logger.bind(tag=TAG).error(f"Error de conexión: {str(e)}-{stack_trace}")
            return
        finally:
            try:
                await self._save_and_close(ws)
            except Exception as final_error:
                self.logger.bind(tag=TAG).error(f"Error en limpieza final: {final_error}")
                # Asegurar cierre de conexión incluso si falla guardar memoria
                try:
                    await self.close(ws)
                except Exception as close_error:
                    self.logger.bind(tag=TAG).error(
                        f"Error al forzar cierre de conexión: {close_error}"
                    )

    async def _save_and_close(self, ws):
        """Guardar memoria y cerrar conexión"""
        try:
            if self.memory:
                # Guardar memoria de forma asíncrona usando pool de hilos
                def save_memory_task():
                    try:
                        # Crear nuevo bucle de eventos (evitar conflicto con bucle principal)
                        loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(loop)
                        loop.run_until_complete(
                            self.memory.save_memory(self.dialogue.dialogue)
                        )
                    except Exception as e:
                        self.logger.bind(tag=TAG).error(f"Error al guardar memoria: {e}")
                    finally:
                        try:
                            loop.close()
                        except Exception:
                            pass

                # Iniciar hilo para guardar memoria, no esperar su finalización
                threading.Thread(target=save_memory_task, daemon=True).start()
        except Exception as e:
            self.logger.bind(tag=TAG).error(f"Error al guardar memoria: {e}")
        finally:
            # Cerrar conexión inmediatamente, no esperar finalización de guardado de memoria
            try:
                await self.close(ws)
            except Exception as close_error:
                self.logger.bind(tag=TAG).error(
                    f"Error al cerrar conexión después de guardar memoria: {close_error}"
                )

    async def _route_message(self, message):
        """Enrutamiento de mensajes"""
        if isinstance(message, str):
            await handleTextMessage(self, message)
        elif isinstance(message, bytes):
            if self.vad is None or self.asr is None:
                return

            # Procesar paquetes de audio desde gateway MQTT
            if self.conn_from_mqtt_gateway and len(message) >= 16:
                handled = await self._process_mqtt_audio_message(message)
                if handled:
                    return

            # Cuando no se necesita procesamiento de encabezado o no hay encabezado, procesar mensaje original directamente
            self.asr_audio_queue.put(message)

    async def _process_mqtt_audio_message(self, message):
        """
        Procesar mensaje de audio desde gateway MQTT, analizar encabezado de 16 bytes y extraer datos de audio

        Args:
            message: Mensaje de audio con encabezado

        Returns:
            bool: Si el mensaje se procesó exitosamente
        """
        try:
            # Extraer información del encabezado
            timestamp = int.from_bytes(message[8:12], "big")
            audio_length = int.from_bytes(message[12:16], "big")

            # Extraer datos de audio
            if audio_length > 0 and len(message) >= 16 + audio_length:
                # Hay longitud especificada, extraer datos de audio precisos
                audio_data = message[16 : 16 + audio_length]
                # Procesamiento ordenado basado en marca de tiempo
                self._process_websocket_audio(audio_data, timestamp)
                return True
            elif len(message) > 16:
                # No hay longitud especificada o longitud inválida, procesar datos restantes después de quitar encabezado
                audio_data = message[16:]
                self.asr_audio_queue.put(audio_data)
                return True
        except Exception as e:
            self.logger.bind(tag=TAG).error(f"Error al analizar paquete de audio WebSocket: {e}")

        # Procesamiento fallido, devolver False indica que necesita continuar procesamiento
        return False

    def _process_websocket_audio(self, audio_data, timestamp):
        """Procesar paquete de audio en formato WebSocket"""
        # Inicializar gestión de secuencia de marcas de tiempo
        if not hasattr(self, "audio_timestamp_buffer"):
            self.audio_timestamp_buffer = {}
            self.last_processed_timestamp = 0
            self.max_timestamp_buffer_size = 20

        # Si la marca de tiempo es incremental, procesar directamente
        if timestamp >= self.last_processed_timestamp:
            self.asr_audio_queue.put(audio_data)
            self.last_processed_timestamp = timestamp

            # Procesar paquetes subsiguientes en buffer
            processed_any = True
            while processed_any:
                processed_any = False
                for ts in sorted(self.audio_timestamp_buffer.keys()):
                    if ts > self.last_processed_timestamp:
                        buffered_audio = self.audio_timestamp_buffer.pop(ts)
                        self.asr_audio_queue.put(buffered_audio)
                        self.last_processed_timestamp = ts
                        processed_any = True
                        break
        else:
            # Paquete desordenado, almacenar temporalmente
            if len(self.audio_timestamp_buffer) < self.max_timestamp_buffer_size:
                self.audio_timestamp_buffer[timestamp] = audio_data
            else:
                self.asr_audio_queue.put(audio_data)

    async def handle_restart(self, message):
        """Procesar solicitud de reinicio del servidor"""
        try:

            self.logger.bind(tag=TAG).info("Instrucción de reinicio del servidor recibida, preparando ejecución...")

            # Enviar respuesta de confirmación
            await self.websocket.send(
                json.dumps(
                    {
                        "type": "server",
                        "status": "success",
                        "message": "Servidor reiniciando...",
                        "content": {"action": "restart"},
                    }
                )
            )

            # Ejecutar operación de reinicio de forma asíncrona
            def restart_server():
                """Método que ejecuta realmente el reinicio"""
                time.sleep(1)
                self.logger.bind(tag=TAG).info("Ejecutando reinicio del servidor...")
                subprocess.Popen(
                    [sys.executable, "app.py"],
                    stdin=sys.stdin,
                    stdout=sys.stdout,
                    stderr=sys.stderr,
                    start_new_session=True,
                )
                os._exit(0)

            # Usar hilo para ejecutar reinicio evitando bloqueo del bucle de eventos
            threading.Thread(target=restart_server, daemon=True).start()

        except Exception as e:
            self.logger.bind(tag=TAG).error(f"Reinicio fallido: {str(e)}")
            await self.websocket.send(
                json.dumps(
                    {
                        "type": "server",
                        "status": "error",
                        "message": f"Reinicio fallido: {str(e)}",
                        "content": {"action": "restart"},
                    }
                )
            )

    def _initialize_components(self):
        try:
            self.selected_module_str = build_module_string(
                self.config.get("selected_module", {})
            )
            self.logger = create_connection_logger(self.selected_module_str)

            """Inicializar componentes"""
            if self.config.get("prompt") is not None:
                user_prompt = self.config["prompt"]
                # Usar prompt rápido para inicializar
                prompt = self.prompt_manager.get_quick_prompt(user_prompt)
                self.change_system_prompt(prompt)
                self.logger.bind(tag=TAG).info(
                    f"Inicialización rápida de componentes: prompt exitoso {prompt[:50]}..."
                )

            """Inicializar componentes locales"""
            if self.vad is None:
                self.vad = self._vad
            if self.asr is None:
                self.asr = self._initialize_asr()

            # Inicializar reconocimiento de huella de voz
            self._initialize_voiceprint()

            # Abrir canal de reconocimiento de voz
            asyncio.run_coroutine_threadsafe(
                self.asr.open_audio_channels(self), self.loop
            )
            if self.tts is None:
                self.tts = self._initialize_tts()
            # Abrir canal de síntesis de voz
            asyncio.run_coroutine_threadsafe(
                self.tts.open_audio_channels(self), self.loop
            )

            """Cargar memoria"""
            self._initialize_memory()
            """Cargar reconocimiento de intención"""
            self._initialize_intent()
            """Inicializar hilos de reporte"""
            self._init_report_threads()
            """Actualizar prompt del sistema"""
            self._init_prompt_enhancement()

        except Exception as e:
            self.logger.bind(tag=TAG).error(f"Error al instanciar componentes: {e}")

    def _init_prompt_enhancement(self):
        # Actualizar información de contexto
        self.prompt_manager.update_context_info(self, self.client_ip)
        enhanced_prompt = self.prompt_manager.build_enhanced_prompt(
            self.config["prompt"], self.device_id, self.client_ip
        )
        if enhanced_prompt:
            self.change_system_prompt(enhanced_prompt)
            self.logger.bind(tag=TAG).debug("Prompt del sistema actualizado con mejoras")

    def _init_report_threads(self):
        """Inicializar hilos de reporte de ASR y TTS"""
        if not self.read_config_from_api or self.need_bind:
            return
        if self.chat_history_conf == 0:
            return
        if self.report_thread is None or not self.report_thread.is_alive():
            self.report_thread = threading.Thread(
                target=self._report_worker, daemon=True
            )
            self.report_thread.start()
            self.logger.bind(tag=TAG).info("Hilo de reporte TTS iniciado")

    def _initialize_tts(self):
        """Inicializar TTS"""
        tts = None
        if not self.need_bind:
            tts = initialize_tts(self.config)

        if tts is None:
            tts = DefaultTTS(self.config, delete_audio_file=True)

        return tts

    def _initialize_asr(self):
        """Inicializar ASR"""
        if self._asr.interface_type == InterfaceType.LOCAL:
            # Si el ASR público es servicio local, devolver directamente
            # Porque una instancia ASR local puede ser compartida por múltiples conexiones
            asr = self._asr
        else:
            # Si el ASR público es servicio remoto, inicializar una nueva instancia
            # Porque ASR remoto involucra conexión websocket e hilo de recepción, necesita una instancia por conexión
            asr = initialize_asr(self.config)

        return asr

    def _initialize_voiceprint(self):
        """Inicializar reconocimiento de huella de voz para la conexión actual"""
        try:
            voiceprint_config = self.config.get("voiceprint", {})
            if voiceprint_config:
                voiceprint_provider = VoiceprintProvider(voiceprint_config)
                if voiceprint_provider is not None and voiceprint_provider.enabled:
                    self.voiceprint_provider = voiceprint_provider
                    self.logger.bind(tag=TAG).info("Función de reconocimiento de huella de voz habilitada dinámicamente al conectar")
                else:
                    self.logger.bind(tag=TAG).warning("Función de reconocimiento de huella de voz habilitada pero configuración incompleta")
            else:
                self.logger.bind(tag=TAG).info("Función de reconocimiento de huella de voz no habilitada")
        except Exception as e:
            self.logger.bind(tag=TAG).warning(f"Error al inicializar reconocimiento de huella de voz: {str(e)}")

    def _initialize_private_config(self):
        """Si se obtiene desde archivo de configuración, realizar segunda instanciación"""
        if not self.read_config_from_api:
            return
        """Obtener configuración diferenciada desde interfaz para segunda instanciación, no reinstanciación completa"""
        try:
            begin_time = time.time()
            private_config = get_private_config_from_api(
                self.config,
                self.headers.get("device-id"),
                self.headers.get("client-id", self.headers.get("device-id")),
            )
            private_config["delete_audio"] = bool(self.config.get("delete_audio", True))
            self.logger.bind(tag=TAG).info(
                f"{time.time() - begin_time} segundos, configuración diferenciada obtenida exitosamente: {json.dumps(filter_sensitive_info(private_config), ensure_ascii=False)}"
            )
        except DeviceNotFoundException as e:
            self.need_bind = True
            private_config = {}
        except DeviceBindException as e:
            self.need_bind = True
            self.bind_code = e.bind_code
            private_config = {}
        except Exception as e:
            self.need_bind = True
            self.logger.bind(tag=TAG).error(f"Error al obtener configuración diferenciada: {e}")
            private_config = {}

        init_llm, init_tts, init_memory, init_intent = (
            False,
            False,
            False,
            False,
        )

        init_vad = check_vad_update(self.common_config, private_config)
        init_asr = check_asr_update(self.common_config, private_config)

        if init_vad:
            self.config["VAD"] = private_config["VAD"]
            self.config["selected_module"]["VAD"] = private_config["selected_module"][
                "VAD"
            ]
        if init_asr:
            self.config["ASR"] = private_config["ASR"]
            self.config["selected_module"]["ASR"] = private_config["selected_module"][
                "ASR"
            ]
        if private_config.get("TTS", None) is not None:
            init_tts = True
            self.config["TTS"] = private_config["TTS"]
            self.config["selected_module"]["TTS"] = private_config["selected_module"][
                "TTS"
            ]
        if private_config.get("LLM", None) is not None:
            init_llm = True
            self.config["LLM"] = private_config["LLM"]
            self.config["selected_module"]["LLM"] = private_config["selected_module"][
                "LLM"
            ]
        if private_config.get("VLLM", None) is not None:
            self.config["VLLM"] = private_config["VLLM"]
            self.config["selected_module"]["VLLM"] = private_config["selected_module"][
                "VLLM"
            ]
        if private_config.get("Memory", None) is not None:
            init_memory = True
            self.config["Memory"] = private_config["Memory"]
            self.config["selected_module"]["Memory"] = private_config[
                "selected_module"
            ]["Memory"]
        if private_config.get("Intent", None) is not None:
            init_intent = True
            self.config["Intent"] = private_config["Intent"]
            model_intent = private_config.get("selected_module", {}).get("Intent", {})
            self.config["selected_module"]["Intent"] = model_intent
            # Cargar configuración de plugins
            if model_intent != "Intent_nointent":
                plugin_from_server = private_config.get("plugins", {})
                for plugin, config_str in plugin_from_server.items():
                    plugin_from_server[plugin] = json.loads(config_str)
                self.config["plugins"] = plugin_from_server
                self.config["Intent"][self.config["selected_module"]["Intent"]][
                    "functions"
                ] = plugin_from_server.keys()
        if private_config.get("prompt", None) is not None:
            self.config["prompt"] = private_config["prompt"]
        # Obtener información de huella de voz
        if private_config.get("voiceprint", None) is not None:
            self.config["voiceprint"] = private_config["voiceprint"]
        if private_config.get("summaryMemory", None) is not None:
            self.config["summaryMemory"] = private_config["summaryMemory"]
        if private_config.get("device_max_output_size", None) is not None:
            self.max_output_size = int(private_config["device_max_output_size"])
        if private_config.get("chat_history_conf", None) is not None:
            self.chat_history_conf = int(private_config["chat_history_conf"])
        if private_config.get("mcp_endpoint", None) is not None:
            self.config["mcp_endpoint"] = private_config["mcp_endpoint"]
        try:
            modules = initialize_modules(
                self.logger,
                private_config,
                init_vad,
                init_asr,
                init_llm,
                init_tts,
                init_memory,
                init_intent,
            )
        except Exception as e:
            self.logger.bind(tag=TAG).error(f"Error al inicializar componentes: {e}")
            modules = {}
        if modules.get("tts", None) is not None:
            self.tts = modules["tts"]
        if modules.get("vad", None) is not None:
            self.vad = modules["vad"]
        if modules.get("asr", None) is not None:
            self.asr = modules["asr"]
        if modules.get("llm", None) is not None:
            self.llm = modules["llm"]
        if modules.get("intent", None) is not None:
            self.intent = modules["intent"]
        if modules.get("memory", None) is not None:
            self.memory = modules["memory"]

    def _initialize_memory(self):
        if self.memory is None:
            return
        """Inicializar módulo de memoria"""
        self.memory.init_memory(
            role_id=self.device_id,
            llm=self.llm,
            summary_memory=self.config.get("summaryMemory", None),
            save_to_file=not self.read_config_from_api,
        )

        # Obtener configuración de resumen de memoria
        memory_config = self.config["Memory"]
        memory_type = self.config["Memory"][self.config["selected_module"]["Memory"]][
            "type"
        ]
        # Si usa nomem, devolver directamente
        if memory_type == "nomem":
            return
        # Usar modo mem_local_short
        elif memory_type == "mem_local_short":
            memory_llm_name = memory_config[self.config["selected_module"]["Memory"]][
                "llm"
            ]
            if memory_llm_name and memory_llm_name in self.config["LLM"]:
                # Si se configuró LLM dedicado, crear instancia independiente de LLM
                from core.utils import llm as llm_utils

                memory_llm_config = self.config["LLM"][memory_llm_name]
                memory_llm_type = memory_llm_config.get("type", memory_llm_name)
                memory_llm = llm_utils.create_instance(
                    memory_llm_type, memory_llm_config
                )
                self.logger.bind(tag=TAG).info(
                    f"LLM dedicado creado para resumen de memoria: {memory_llm_name}, tipo: {memory_llm_type}"
                )
                self.memory.set_llm(memory_llm)
            else:
                # De lo contrario usar LLM principal
                self.memory.set_llm(self.llm)
                self.logger.bind(tag=TAG).info("Usando LLM principal como modelo de reconocimiento de intención")

    def _initialize_intent(self):
        if self.intent is None:
            return
        self.intent_type = self.config["Intent"][
            self.config["selected_module"]["Intent"]
        ]["type"]
        if self.intent_type == "function_call" or self.intent_type == "intent_llm":
            self.load_function_plugin = True
        """Inicializar módulo de reconocimiento de intención"""
        # Obtener configuración de reconocimiento de intención
        intent_config = self.config["Intent"]
        intent_type = self.config["Intent"][self.config["selected_module"]["Intent"]][
            "type"
        ]

        # Si usa nointent, devolver directamente
        if intent_type == "nointent":
            return
        # Usar modo intent_llm
        elif intent_type == "intent_llm":
            intent_llm_name = intent_config[self.config["selected_module"]["Intent"]][
                "llm"
            ]

            if intent_llm_name and intent_llm_name in self.config["LLM"]:
                # Si se configuró LLM dedicado, crear instancia independiente de LLM
                from core.utils import llm as llm_utils

                intent_llm_config = self.config["LLM"][intent_llm_name]
                intent_llm_type = intent_llm_config.get("type", intent_llm_name)
                intent_llm = llm_utils.create_instance(
                    intent_llm_type, intent_llm_config
                )
                self.logger.bind(tag=TAG).info(
                    f"LLM dedicado creado para reconocimiento de intención: {intent_llm_name}, tipo: {intent_llm_type}"
                )
                self.intent.set_llm(intent_llm)
            else:
                # De lo contrario usar LLM principal
                self.intent.set_llm(self.llm)
                self.logger.bind(tag=TAG).info("Usando LLM principal como modelo de reconocimiento de intención")

        """Cargar manejador de herramientas unificado"""
        self.func_handler = UnifiedToolHandler(self)

        # Inicializar manejador de herramientas de forma asíncrona
        if hasattr(self, "loop") and self.loop:
            asyncio.run_coroutine_threadsafe(self.func_handler._initialize(), self.loop)

    def change_system_prompt(self, prompt):
        self.prompt = prompt
        # Actualizar prompt del sistema al contexto
        self.dialogue.update_system_message(self.prompt)

    def chat(self, query, depth=0):
        if query is not None:
            self.logger.bind(tag=TAG).info(f"Modelo grande recibió mensaje del usuario: {query}")

        # Crear nuevo ID de sesión y enviar solicitud FIRST cuando es nivel superior
        if depth == 0:
            self.llm_finish_task = False
            self.sentence_id = str(uuid.uuid4().hex)
            self.dialogue.put(Message(role="user", content=query))
            self.tts.tts_text_queue.put(
                TTSMessageDTO(
                    sentence_id=self.sentence_id,
                    sentence_type=SentenceType.FIRST,
                    content_type=ContentType.ACTION,
                )
            )

        # 设置最大递归深度，避免无限循环，可根据实际需求调整
        MAX_DEPTH = 5
        force_final_answer = False  # 标记是否强制最终回答

        if depth >= MAX_DEPTH:
            self.logger.bind(tag=TAG).debug(f"已达到最大工具调用深度 {MAX_DEPTH}，将强制基于现有信息回答")
            force_final_answer = True
            # 添加系统指令，要求 LLM 基于现有信息回答
            self.dialogue.put(Message(
                role="user",
                content="[系统提示] 已达到最大工具调用次数限制，请你基于目前已经获取的所有信息，直接给出最终答案。不要再尝试调用任何工具。"
            ))

        # Define intent functions
        functions = None
        # 达到最大深度时，禁用工具调用，强制 LLM 直接回答
        if self.intent_type == "function_call" and hasattr(self, "func_handler") and not force_final_answer:
            functions = self.func_handler.get_functions()
        response_message = []

        try:
            # Usar diálogo con memoria
            memory_str = None
            if self.memory is not None:
                future = asyncio.run_coroutine_threadsafe(
                    self.memory.query_memory(query), self.loop
                )
                memory_str = future.result()

            if self.intent_type == "function_call" and functions is not None:
                # Usar interfaz streaming que soporta functions
                llm_responses = self.llm.response_with_functions(
                    self.session_id,
                    self.dialogue.get_llm_dialogue_with_memory(
                        memory_str, self.config.get("voiceprint", {})
                    ),
                    functions=functions,
                )
            else:
                llm_responses = self.llm.response(
                    self.session_id,
                    self.dialogue.get_llm_dialogue_with_memory(
                        memory_str, self.config.get("voiceprint", {})
                    ),
                )
        except Exception as e:
            self.logger.bind(tag=TAG).error(f"Error de procesamiento LLM {query}: {e}")
            return None

        # Procesar respuesta streaming
        tool_call_flag = False
        # 支持多个并行工具调用 - 使用列表存储
        tool_calls_list = []  # 格式: [{"id": "", "name": "", "arguments": ""}]
        content_arguments = ""
        self.client_abort = False
        emotion_flag = True
        for response in llm_responses:
            if self.client_abort:
                break
            if self.intent_type == "function_call" and functions is not None:
                content, tools_call = response
                if "content" in response:
                    content = response["content"]
                    tools_call = None
                if content is not None and len(content) > 0:
                    content_arguments += content

                if not tool_call_flag and content_arguments.startswith("<tool_call>"):
                    # print("content_arguments", content_arguments)
                    tool_call_flag = True

                if tools_call is not None and len(tools_call) > 0:
                    tool_call_flag = True
                    self._merge_tool_calls(tool_calls_list, tools_call)
            else:
                content = response

            # Obtener emoción/expresión en respuesta de llm, solo una vez al inicio de cada ronda de diálogo
            if emotion_flag and content is not None and content.strip():
                asyncio.run_coroutine_threadsafe(
                    textUtils.get_emotion(self, content),
                    self.loop,
                )
                emotion_flag = False

            if content is not None and len(content) > 0:
                if not tool_call_flag:
                    response_message.append(content)
                    self.tts.tts_text_queue.put(
                        TTSMessageDTO(
                            sentence_id=self.sentence_id,
                            sentence_type=SentenceType.MIDDLE,
                            content_type=ContentType.TEXT,
                            content_detail=content,
                        )
                    )
        # Procesar function call
        if tool_call_flag:
            bHasError = False
            # 处理基于文本的工具调用格式
            if len(tool_calls_list) == 0 and content_arguments:
                a = extract_json_from_string(content_arguments)
                if a is not None:
                    try:
                        content_arguments_json = json.loads(a)
                        tool_calls_list.append({
                            "id": str(uuid.uuid4().hex),
                            "name": content_arguments_json["name"],
                            "arguments": json.dumps(content_arguments_json["arguments"], ensure_ascii=False)
                        })
                    except Exception as e:
                        bHasError = True
                        response_message.append(a)
                else:
                    bHasError = True
                    response_message.append(content_arguments)
                if bHasError:
                    self.logger.bind(tag=TAG).error(
                        f"function call error: {content_arguments}"
                    )
            if not bHasError and len(tool_calls_list) > 0:
                # Si el modelo grande necesita procesar una ronda primero, agregar logs de la situación después del procesamiento
                if len(response_message) > 0:
                    text_buff = "".join(response_message)
                    self.tts_MessageText = text_buff
                    self.dialogue.put(Message(role="assistant", content=text_buff))
                response_message.clear()

                self.logger.bind(tag=TAG).debug(
                    f"检测到 {len(tool_calls_list)} 个工具调用"
                )

                # 收集所有工具调用的 Future
                futures_with_data = []
                for tool_call_data in tool_calls_list:
                    self.logger.bind(tag=TAG).debug(
                        f"function_name={tool_call_data['name']}, function_id={tool_call_data['id']}, function_arguments={tool_call_data['arguments']}"
                    )

                    future = asyncio.run_coroutine_threadsafe(
                        self.func_handler.handle_llm_function_call(self, tool_call_data),
                        self.loop,
                    )
                    futures_with_data.append((future, tool_call_data))

                # 等待协程结束（实际等待时长为最慢的那个）
                tool_results = []
                for future, tool_call_data in futures_with_data:
                    result = future.result()  
                    tool_results.append((result, tool_call_data))

                # 统一处理所有工具调用结果
                if tool_results:
                    self._handle_function_result(tool_results, depth=depth)

        # Almacenar contenido del diálogo
        if len(response_message) > 0:
            text_buff = "".join(response_message)
            self.tts_MessageText = text_buff
            self.dialogue.put(Message(role="assistant", content=text_buff))
        if depth == 0:
            self.tts.tts_text_queue.put(
                TTSMessageDTO(
                    sentence_id=self.sentence_id,
                    sentence_type=SentenceType.LAST,
                    content_type=ContentType.ACTION,
                )
            )

            self.llm_finish_task = True
            # Usar lambda para cálculo diferido, solo ejecutar get_llm_dialogue() en nivel DEBUG
            self.logger.bind(tag=TAG).debug(
                lambda: json.dumps(
                    self.dialogue.get_llm_dialogue(), indent=4, ensure_ascii=False
                )
            )

        return True

    def _handle_function_result(self, tool_results, depth):
        need_llm_tools = []

        for result, tool_call_data in tool_results:
            if result.action in [Action.RESPONSE, Action.NOTFOUND, Action.ERROR]:  # 直接回复前端
                text = result.response if result.response else result.result
                self.tts.tts_one_sentence(self, ContentType.TEXT, content_detail=text)
                self.dialogue.put(Message(role="assistant", content=text))
            elif result.action == Action.REQLLM:
                # 收集需要 LLM 处理的工具
                need_llm_tools.append((result, tool_call_data))
            else:
                pass

        if need_llm_tools:
            all_tool_calls = [
                {
                    "id": tool_call_data["id"],
                    "function": {
                        "arguments": (
                            "{}"
                            if tool_call_data["arguments"] == ""
                            else tool_call_data["arguments"]
                        ),
                        "name": tool_call_data["name"],
                    },
                    "type": "function",
                    "index": idx,
                }
                for idx, (_, tool_call_data) in enumerate(need_llm_tools)
            ]
            self.dialogue.put(Message(role="assistant", tool_calls=all_tool_calls))

            for result, tool_call_data in need_llm_tools:
                text = result.result
                if text is not None and len(text) > 0:
                    self.dialogue.put(
                        Message(
                            role="tool",
                            tool_call_id=str(uuid.uuid4()) if tool_call_data["id"] is None else tool_call_data["id"],
                            content=text,
                        )
                    )

            self.chat(None, depth=depth + 1)

    def _report_worker(self):
        """Hilo de trabajo para reporte de historial de chat"""
        while not self.stop_event.is_set():
            try:
                # Obtener datos de la cola, configurar timeout para verificar evento de detención periódicamente
                item = self.report_queue.get(timeout=1)
                if item is None:  # Detectar objeto poison pill
                    break
                try:
                    # Verificar estado del pool de hilos
                    if self.executor is None:
                        continue
                    # Enviar tarea al pool de hilos
                    self.executor.submit(self._process_report, *item)
                except Exception as e:
                    self.logger.bind(tag=TAG).error(f"Excepción en hilo de reporte de historial de chat: {e}")
            except queue.Empty:
                continue
            except Exception as e:
                self.logger.bind(tag=TAG).error(f"Excepción en hilo de trabajo de reporte de historial de chat: {e}")

        self.logger.bind(tag=TAG).info("Hilo de reporte de historial de chat ha finalizado")

    def _process_report(self, type, text, audio_data, report_time):
        """Procesar tarea de reporte"""
        try:
            # Ejecutar reporte (pasar datos binarios)
            report(self, type, text, audio_data, report_time)
        except Exception as e:
            self.logger.bind(tag=TAG).error(f"Excepción en procesamiento de reporte: {e}")
        finally:
            # Marcar tarea como completada
            self.report_queue.task_done()

    def clearSpeakStatus(self):
        self.client_is_speaking = False
        self.logger.bind(tag=TAG).debug(f"Limpiar estado de habla del servidor")

    async def close(self, ws=None):
        """Método de limpieza de recursos"""
        try:
            # Limpiar buffer de audio
            if hasattr(self, "audio_buffer"):
                self.audio_buffer.clear()

            # Cancelar tarea de timeout
            if self.timeout_task and not self.timeout_task.done():
                self.timeout_task.cancel()
                try:
                    await self.timeout_task
                except asyncio.CancelledError:
                    pass
                self.timeout_task = None

            # Limpiar recursos del manejador de herramientas
            if hasattr(self, "func_handler") and self.func_handler:
                try:
                    await self.func_handler.cleanup()
                except Exception as cleanup_error:
                    self.logger.bind(tag=TAG).error(
                        f"Error al limpiar manejador de herramientas: {cleanup_error}"
                    )

            # Activar evento de detención
            if self.stop_event:
                self.stop_event.set()

            # Vaciar colas de tareas
            self.clear_queues()

            # Cerrar conexión WebSocket
            try:
                if ws:
                    # Verificar estado de WebSocket de forma segura y cerrar
                    try:
                        if hasattr(ws, "closed") and not ws.closed:
                            await ws.close()
                        elif hasattr(ws, "state") and ws.state.name != "CLOSED":
                            await ws.close()
                        else:
                            # Si no tiene atributo closed, intentar cerrar directamente
                            await ws.close()
                    except Exception:
                        # Si falla el cierre, ignorar error
                        pass
                elif self.websocket:
                    try:
                        if (
                            hasattr(self.websocket, "closed")
                            and not self.websocket.closed
                        ):
                            await self.websocket.close()
                        elif (
                            hasattr(self.websocket, "state")
                            and self.websocket.state.name != "CLOSED"
                        ):
                            await self.websocket.close()
                        else:
                            # Si no tiene atributo closed, intentar cerrar directamente
                            await self.websocket.close()
                    except Exception:
                        # Si falla el cierre, ignorar error
                        pass
            except Exception as ws_error:
                self.logger.bind(tag=TAG).error(f"Error al cerrar conexión WebSocket: {ws_error}")

            if self.tts:
                await self.tts.close()

            # Finalmente cerrar pool de hilos (evitar bloqueo)
            if self.executor:
                try:
                    self.executor.shutdown(wait=False)
                except Exception as executor_error:
                    self.logger.bind(tag=TAG).error(
                        f"Error al cerrar pool de hilos: {executor_error}"
                    )
                self.executor = None

            self.logger.bind(tag=TAG).info("Recursos de conexión liberados")
        except Exception as e:
            self.logger.bind(tag=TAG).error(f"Error al cerrar conexión: {e}")
        finally:
            # Asegurar que el evento de detención esté configurado
            if self.stop_event:
                self.stop_event.set()

    def clear_queues(self):
        """Vaciar todas las colas de tareas"""
        if self.tts:
            self.logger.bind(tag=TAG).debug(
                f"Iniciando limpieza: Tamaño cola TTS={self.tts.tts_text_queue.qsize()}, Tamaño cola audio={self.tts.tts_audio_queue.qsize()}"
            )

            # Usar método no bloqueante para vaciar colas
            for q in [
                self.tts.tts_text_queue,
                self.tts.tts_audio_queue,
                self.report_queue,
            ]:
                if not q:
                    continue
                while True:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        break

            self.logger.bind(tag=TAG).debug(
                f"Limpieza finalizada: Tamaño cola TTS={self.tts.tts_text_queue.qsize()}, Tamaño cola audio={self.tts.tts_audio_queue.qsize()}"
            )

    def reset_vad_states(self):
        self.client_audio_buffer = bytearray()
        self.client_have_voice = False
        self.client_voice_stop = False
        self.logger.bind(tag=TAG).debug("VAD states reset.")

    def chat_and_close(self, text):
        """Chat with the user and then close the connection"""
        try:
            # Use the existing chat method
            self.chat(text)

            # After chat is complete, close the connection
            self.close_after_chat = True
        except Exception as e:
            self.logger.bind(tag=TAG).error(f"Chat and close error: {str(e)}")

    async def _check_timeout(self):
        """Verificar timeout de conexión"""
        try:
            while not self.stop_event.is_set():
                # Verificar si hay timeout (solo cuando la marca de tiempo ya está inicializada)
                if self.last_activity_time > 0.0:
                    current_time = time.time() * 1000
                    if (
                        current_time - self.last_activity_time
                        > self.timeout_seconds * 1000
                    ):
                        if not self.stop_event.is_set():
                            self.logger.bind(tag=TAG).info("Conexión expirada, preparando cierre")
                            # Configurar evento de detención, prevenir procesamiento duplicado
                            self.stop_event.set()
                            # Usar try-except para envolver operación de cierre, asegurar que no bloquee por excepciones
                            try:
                                await self.close(self.websocket)
                            except Exception as close_error:
                                self.logger.bind(tag=TAG).error(
                                    f"Error al cerrar conexión por timeout: {close_error}"
                                )
                        break
                # Verificar cada 10 segundos, evitar demasiada frecuencia
                await asyncio.sleep(10)
        except Exception as e:
            self.logger.bind(tag=TAG).error(f"Error en tarea de verificación de timeout: {e}")
        finally:
            self.logger.bind(tag=TAG).info("Tarea de verificación de timeout ha finalizado")

    def _merge_tool_calls(self, tool_calls_list, tools_call):
        """合并工具调用列表

        Args:
            tool_calls_list: 已收集的工具调用列表
            tools_call: 新的工具调用
        """
        for tool_call in tools_call:
            tool_index = getattr(tool_call, 'index', None)
            if tool_index is None:
                if tool_call.function.name:
                    # 有 function_name，说明是新的工具调用
                    tool_index = len(tool_calls_list)
                else:
                    tool_index = len(tool_calls_list) - 1 if tool_calls_list else 0

            # 确保列表有足够的位置
            if tool_index >= len(tool_calls_list):
                tool_calls_list.append({"id": "", "name": "", "arguments": ""})

            # 更新工具调用信息
            if tool_call.id:
                tool_calls_list[tool_index]["id"] = tool_call.id
            if tool_call.function.name:
                tool_calls_list[tool_index]["name"] = tool_call.function.name
            if tool_call.function.arguments:
                tool_calls_list[tool_index]["arguments"] += tool_call.function.arguments

