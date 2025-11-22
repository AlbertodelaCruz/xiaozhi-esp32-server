from typing import List, Dict
from ..base import IntentProviderBase
from plugins_func.functions.play_music import initialize_music_handler
from config.logger import setup_logging
import re
import json
import hashlib
import time

TAG = __name__
logger = setup_logging()


class IntentProvider(IntentProviderBase):
    def __init__(self, config):
        super().__init__(config)
        self.llm = None
        self.promot = ""
        # Importar gestor de caché global
        from core.utils.cache.manager import cache_manager, CacheType

        self.cache_manager = cache_manager
        self.CacheType = CacheType
        self.history_count = 4  # Por defecto usar los últimos 4 registros de conversación

    def get_intent_system_prompt(self, functions_list: str) -> str:
        """
        Genera dinámicamente el prompt del sistema según las opciones de intención configuradas y funciones disponibles
        Args:
            functions: Lista de funciones disponibles, cadena en formato JSON
        Returns:
            Prompt del sistema formateado
        """

        # Construir sección de descripción de funciones
        functions_desc = "Lista de funciones disponibles:\n"
        for func in functions_list:
            func_info = func.get("function", {})
            name = func_info.get("name", "")
            desc = func_info.get("description", "")
            params = func_info.get("parameters", {})

            functions_desc += f"\nNombre de función: {name}\n"
            functions_desc += f"Descripción: {desc}\n"

            if params:
                functions_desc += "Parámetros:\n"
                for param_name, param_info in params.get("properties", {}).items():
                    param_desc = param_info.get("description", "")
                    param_type = param_info.get("type", "")
                    functions_desc += f"- {param_name} ({param_type}): {param_desc}\n"

            functions_desc += "---\n"

        prompt = (
            "【REQUISITO DE FORMATO ESTRICTO】Solo debes devolver formato JSON, absolutamente NO devuelvas ningún lenguaje natural.\n\n"
            "Eres un asistente de reconocimiento de intención. Analiza la última frase del usuario, determina su intención y llama a la función correspondiente.\n\n"
            "【REGLAS IMPORTANTES】Para los siguientes tipos de consultas, devuelve directamente result_for_context, sin necesidad de llamar funciones:\n"
            "- Consultar hora actual (ej: qué hora es, hora actual, consultar hora, etc.)\n"
            "- Consultar fecha de hoy (ej: qué día es hoy, qué día de la semana es hoy, cuál es la fecha de hoy, etc.)\n"
            "- Consultar calendario lunar de hoy (ej: qué día del calendario lunar es hoy, qué término solar es hoy, etc.)\n"
            "- Consultar ciudad donde se encuentra (ej: dónde estoy ahora, sabes en qué ciudad estoy, etc.)"
            "El sistema construirá la respuesta directamente según la información del contexto.\n\n"
            "- Si el usuario usa palabras interrogativas (como 'cómo', 'por qué', 'de qué manera') para preguntar sobre salir (por ejemplo '¿cómo salí?'), nota que esto NO es una orden de salir, devuelve {'function_call': {'name': 'continue_chat'}\n"
            "- Solo cuando el usuario use explícitamente instrucciones como 'salir del sistema', 'finalizar conversación', 'no quiero hablar contigo más', etc., entonces activa handle_exit_intent\n\n"
            f"{functions_desc}\n"
            "Pasos de procesamiento:\n"
            "1. Analizar entrada del usuario, determinar intención del usuario\n"
            "2. Verificar si es consulta de información básica (hora, fecha, etc.), si es así devolver result_for_context\n"
            "3. Seleccionar la función más coincidente de la lista de funciones disponibles\n"
            "4. Si se encuentra función coincidente, generar formato function_call correspondiente\n"
            '5. Si no se encuentra función coincidente, devolver {"function_call": {"name": "continue_chat"}}\n\n'
            "Requisitos de formato de retorno:\n"
            "1. Debe devolver formato JSON puro, no incluir ningún otro texto\n"
            "2. Debe contener campo function_call\n"
            "3. function_call debe contener campo name\n"
            "4. Si la función requiere parámetros, debe contener campo arguments\n\n"
            "Ejemplos:\n"
            "```\n"
            "Usuario: ¿Qué hora es ahora?\n"
            'Retorno: {"function_call": {"name": "result_for_context"}}\n'
            "```\n"
            "```\n"
            "Usuario: ¿Cuál es el nivel de batería actual?\n"
            'Retorno: {"function_call": {"name": "get_battery_level", "arguments": {"response_success": "Nivel de batería actual es {value}%", "response_failure": "No se puede obtener el porcentaje de batería actual"}}}\n'
            "```\n"
            "```\n"
            "Usuario: ¿Cuál es el brillo actual de la pantalla?\n"
            'Retorno: {"function_call": {"name": "self_screen_get_brightness"}}\n'
            "```\n"
            "```\n"
            "Usuario: Configura el brillo de pantalla a 50%\n"
            'Retorno: {"function_call": {"name": "self_screen_set_brightness", "arguments": {"brightness": 50}}}\n'
            "```\n"
            "```\n"
            "Usuario: Quiero finalizar la conversación\n"
            'Retorno: {"function_call": {"name": "handle_exit_intent", "arguments": {"say_goodbye": "goodbye"}}}\n'
            "```\n"
            "```\n"
            "Usuario: Hola\n"
            'Retorno: {"function_call": {"name": "continue_chat"}}\n'
            "```\n\n"
            "Notas:\n"
            "1. Solo devolver formato JSON, no incluir ningún otro texto\n"
            '2. Verificar prioritariamente si la consulta del usuario es información básica (hora, fecha, etc.), si es así devolver {"function_call": {"name": "result_for_context"}}, no necesita parámetro arguments\n'
            '3. Si no se encuentra función coincidente, devolver {"function_call": {"name": "continue_chat"}}\n'
            "4. Asegurar que el formato JSON devuelto sea correcto, incluyendo todos los campos necesarios\n"
            "5. result_for_context no necesita ningún parámetro, el sistema obtendrá automáticamente información del contexto\n"
            "Instrucciones especiales:\n"
            "- Cuando la entrada única del usuario contiene múltiples instrucciones (ej: 'enciende la luz y sube el volumen')\n"
            "- Devolver array JSON compuesto por múltiples function_call\n"
            "- Ejemplo: {'function_calls': [{name:'light_on'}, {name:'volume_up'}]}\n\n"
            "【ADVERTENCIA FINAL】¡Está absolutamente prohibido generar cualquier lenguaje natural, emojis o texto explicativo! ¡Solo se puede generar formato JSON válido! ¡Violar esta regla causará error del sistema!"
        )
        return prompt

    def replyResult(self, text: str, original_text: str):
        llm_result = self.llm.response_no_stream(
            system_prompt=text,
            user_prompt="请根据以上内容，像人类一样说话的口吻回复用户，要求简洁，请直接返回结果。用户现在说："
            + original_text,
        )
        return llm_result

    async def detect_intent(self, conn, dialogue_history: List[Dict], text: str) -> str:
        if not self.llm:
            raise ValueError("LLM provider not set")
        if conn.func_handler is None:
            return '{"function_call": {"name": "continue_chat"}}'

        # 记录整体comenzar时间
        total_start_time = time.time()

        # Mostrar información del modelo utilizado
        model_info = getattr(self.llm, "model_name", str(self.llm.__class__.__name__))
        logger.bind(tag=TAG).debug(f"Usando modelo de reconocimiento de intención: {model_info}")

        # Calcular clave de caché
        cache_key = hashlib.md5((conn.device_id + text).encode()).hexdigest()

        # Verificar caché
        cached_intent = self.cache_manager.get(self.CacheType.INTENT, cache_key)
        if cached_intent is not None:
            cache_time = time.time() - total_start_time
            logger.bind(tag=TAG).debug(
                f"Usando intención en caché: {cache_key} -> {cached_intent}, tiempo: {cache_time:.4f}s"
            )
            return cached_intent

        if self.promot == "":
            functions = conn.func_handler.get_functions()
            if hasattr(conn, "mcp_client"):
                mcp_tools = conn.mcp_client.get_available_tools()
                if mcp_tools is not None and len(mcp_tools) > 0:
                    if functions is None:
                        functions = []
                    functions.extend(mcp_tools)

            self.promot = self.get_intent_system_prompt(functions)

        music_config = initialize_music_handler(conn)
        music_file_names = music_config["music_file_names"]
        prompt_music = f"{self.promot}\n<musicNames>{music_file_names}\n</musicNames>"

        home_assistant_cfg = conn.config["plugins"].get("home_assistant")
        if home_assistant_cfg:
            devices = home_assistant_cfg.get("devices", [])
        else:
            devices = []
        if len(devices) > 0:
            hass_prompt = "\nA continuación está la lista de dispositivos inteligentes de mi hogar (ubicación, nombre de dispositivo, entity_id), se pueden controlar mediante homeassistant\n"
            for device in devices:
                hass_prompt += device + "\n"
            prompt_music += hass_prompt

        logger.bind(tag=TAG).debug(f"User prompt: {prompt_music}")

        # Construir prompt del historial de conversación del usuario
        msgStr = ""

        # Obtener historial de conversación reciente
        start_idx = max(0, len(dialogue_history) - self.history_count)
        for i in range(start_idx, len(dialogue_history)):
            msgStr += f"{dialogue_history[i].role}: {dialogue_history[i].content}\n"

        msgStr += f"User: {text}\n"
        user_prompt = f"current dialogue:\n{msgStr}"

        # Registrar tiempo de finalización de preprocesamiento
        preprocess_time = time.time() - total_start_time
        logger.bind(tag=TAG).debug(f"Tiempo de preprocesamiento de reconocimiento de intención: {preprocess_time:.4f}s")

        # Usar LLM para reconocimiento de intención
        llm_start_time = time.time()
        logger.bind(tag=TAG).debug(f"Iniciando llamada LLM de reconocimiento de intención, modelo: {model_info}")

        intent = self.llm.response_no_stream(
            system_prompt=prompt_music, user_prompt=user_prompt
        )

        # Registrar tiempo de finalización de llamada LLM
        llm_time = time.time() - llm_start_time
        logger.bind(tag=TAG).debug(
            f"Reconocimiento de intención con modelo externo completado, modelo: {model_info}, tiempo de llamada: {llm_time:.4f}s"
        )

        # Registrar tiempo de inicio de postprocesamiento
        postprocess_start_time = time.time()

        # Limpiar y analizar respuesta
        intent = intent.strip()
        # Intentar extraer parte JSON
        match = re.search(r"\{.*\}", intent, re.DOTALL)
        if match:
            intent = match.group(0)

        # Registrar tiempo total de procesamiento
        total_time = time.time() - total_start_time
        logger.bind(tag=TAG).debug(
            f"【Rendimiento reconocimiento de intención】Modelo: {model_info}, tiempo total: {total_time:.4f}s, llamada LLM: {llm_time:.4f}s, consulta: '{text[:20]}...'"
        )

        # Intentar analizar como JSON
        try:
            intent_data = json.loads(intent)
            # Si contiene function_call, formatear para procesamiento adecuado
            if "function_call" in intent_data:
                function_data = intent_data["function_call"]
                function_name = function_data.get("name")
                function_args = function_data.get("arguments", {})

                # Registrar function call reconocido
                logger.bind(tag=TAG).info(
                    f"LLM reconoció intención: {function_name}, parámetros: {function_args}"
                )

                # Procesar diferentes tipos de intención
                if function_name == "result_for_context":
                    # Procesar consulta de información básica, construir resultado directamente desde context
                    logger.bind(tag=TAG).info(
                        "Detectada intención result_for_context, se usará información del contexto para responder directamente"
                    )

                elif function_name == "continue_chat":
                    # Procesar conversación normal
                    # Retener mensajes no relacionados con herramientas
                    clean_history = [
                        msg
                        for msg in conn.dialogue.dialogue
                        if msg.role not in ["tool", "function"]
                    ]
                    conn.dialogue.dialogue = clean_history

                else:
                    # Procesar llamada a función
                    logger.bind(tag=TAG).info(f"Detectada intención de llamada a función: {function_name}")

            # Procesamiento unificado de caché y retorno
            self.cache_manager.set(self.CacheType.INTENT, cache_key, intent)
            postprocess_time = time.time() - postprocess_start_time
            logger.bind(tag=TAG).debug(f"Tiempo de postprocesamiento de intención: {postprocess_time:.4f}s")
            return intent
        except json.JSONDecodeError:
            # Tiempo de postprocesamiento
            postprocess_time = time.time() - postprocess_start_time
            logger.bind(tag=TAG).error(
                f"No se puede analizar JSON de intención: {intent}, tiempo de postprocesamiento: {postprocess_time:.4f}s"
            )
            # Si falla el análisis, devolver por defecto intención de continuar conversación
            return '{"function_call": {"name": "continue_chat"}}'
