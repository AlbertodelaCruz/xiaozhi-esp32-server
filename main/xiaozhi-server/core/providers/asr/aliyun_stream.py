import json
import time
import uuid
import hmac
import base64
import hashlib
import asyncio
import requests
import websockets
import opuslib_next
import random
from typing import Optional, Tuple, List
from urllib import parse
from datetime import datetime
from config.logger import setup_logging
from core.providers.asr.base import ASRProviderBase
from core.providers.asr.dto.dto import InterfaceType

TAG = __name__
logger = setup_logging()


class AccessToken:
    @staticmethod
    def _encode_text(text):
        encoded_text = parse.quote_plus(text)
        return encoded_text.replace("+", "%20").replace("*", "%2A").replace("%7E", "~")

    @staticmethod
    def _encode_dict(dic):
        keys = dic.keys()
        dic_sorted = [(key, dic[key]) for key in sorted(keys)]
        encoded_text = parse.urlencode(dic_sorted)
        return encoded_text.replace("+", "%20").replace("*", "%2A").replace("%7E", "~")

    @staticmethod
    def create_token(access_key_id, access_key_secret):
        parameters = {
            "AccessKeyId": access_key_id,
            "Action": "CreateToken",
            "Format": "JSON",
            "RegionId": "cn-shanghai",
            "SignatureMethod": "HMAC-SHA1",
            "SignatureNonce": str(uuid.uuid1()),
            "SignatureVersion": "1.0",
            "Timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "Version": "2019-02-28",
        }
        query_string = AccessToken._encode_dict(parameters)
        string_to_sign = (
            "GET" + "&" + AccessToken._encode_text("/") + "&" + AccessToken._encode_text(query_string)
        )
        secreted_string = hmac.new(
            bytes(access_key_secret + "&", encoding="utf-8"),
            bytes(string_to_sign, encoding="utf-8"),
            hashlib.sha1,
        ).digest()
        signature = base64.b64encode(secreted_string)
        signature = AccessToken._encode_text(signature)
        full_url = "http://nls-meta.cn-shanghai.aliyuncs.com/?Signature=%s&%s" % (signature, query_string)
        response = requests.get(full_url)
        if response.ok:
            root_obj = response.json()
            if "Token" in root_obj:
                return root_obj["Token"]["Id"], root_obj["Token"]["ExpireTime"]
        return None, None


class ASRProvider(ASRProviderBase):
    def __init__(self, config, delete_audio_file):
        super().__init__()
        self.interface_type = InterfaceType.STREAM
        self.config = config
        self.text = ""
        self.decoder = opuslib_next.Decoder(16000, 1)
        self.asr_ws = None
        self.forward_task = None
        self.is_processing = False
        self.server_ready = False  # Estado de preparación del servidor

        # Configuración básica
        self.access_key_id = config.get("access_key_id")
        self.access_key_secret = config.get("access_key_secret")
        self.appkey = config.get("appkey")
        self.token = config.get("token")
        self.host = config.get("host", "nls-gateway-cn-shanghai.aliyuncs.com")
        # Si la dirección configurada es interna (contiene -internal.aliyuncs.com), usar protocolo ws, por defecto es wss
        if "-internal." in self.host:
            self.ws_url = f"ws://{self.host}/ws/v1"
        else:
            # Usar protocolo wss por defecto
            self.ws_url = f"wss://{self.host}/ws/v1"

        self.max_sentence_silence = config.get("max_sentence_silence")
        self.output_dir = config.get("output_dir", "./audio_output")
        self.delete_audio_file = delete_audio_file
        self.expire_time = None

        self.task_id = uuid.uuid4().hex

        # Gestión de Token
        if self.access_key_id and self.access_key_secret:
            self._refresh_token()
        elif not self.token:
            raise ValueError("必须提供access_key_id+access_key_secret或者直接提供token")

    def _refresh_token(self):
        """Refrescar Token"""
        self.token, expire_time_str = AccessToken.create_token(self.access_key_id, self.access_key_secret)
        if not self.token:
            raise ValueError("无法获取有效的访问Token")
        
        try:
            expire_str = str(expire_time_str).strip()
            if expire_str.isdigit():
                expire_time = datetime.fromtimestamp(int(expire_str))
            else:
                expire_time = datetime.strptime(expire_str, "%Y-%m-%dT%H:%M:%SZ")
            self.expire_time = expire_time.timestamp() - 60
        except:
            self.expire_time = None

    def _is_token_expired(self):
        """Verificar si el Token ha expirado"""
        return self.expire_time and time.time() > self.expire_time

    async def open_audio_channels(self, conn):
        await super().open_audio_channels(conn)

    async def receive_audio(self, conn, audio, audio_have_voice):
        # Inicializar caché de audio
        if not hasattr(conn, 'asr_audio_for_voiceprint'):
            conn.asr_audio_for_voiceprint = []

        # Almacenar datos de audio
        if audio:
            conn.asr_audio_for_voiceprint.append(audio)
        
        conn.asr_audio.append(audio)
        conn.asr_audio = conn.asr_audio[-10:]

        # Solo establecer conexión cuando hay sonido y no hay conexión activa
        if audio_have_voice and not self.is_processing:
            try:
                await self._start_recognition(conn)
            except Exception as e:
                logger.bind(tag=TAG).error(f"Error al iniciar reconocimiento: {str(e)}")
                await self._cleanup(conn)
                return

        if self.asr_ws and self.is_processing and self.server_ready:
            try:
                pcm_frame = self.decoder.decode(audio, 960)
                await self.asr_ws.send(pcm_frame)
            except Exception as e:
                logger.bind(tag=TAG).warning(f"Error al enviar audio: {str(e)}")
                await self._cleanup(conn)

    async def _start_recognition(self, conn):
        """Iniciar sesión de reconocimiento"""
        if self._is_token_expired():
            self._refresh_token()

        # Establecer conexión
        headers = {"X-NLS-Token": self.token}
        self.asr_ws = await websockets.connect(
            self.ws_url,
            additional_headers=headers,
            max_size=1000000000,
            ping_interval=None,
            ping_timeout=None,
            close_timeout=5,
        )

        self.task_id = uuid.uuid4().hex

        logger.bind(tag=TAG).debug(f"Conexión WebSocket establecida exitosamente, task_id: {self.task_id}")

        self.is_processing = True
        self.server_ready = False  # Reiniciar estado de preparación del servidor
        self.forward_task = asyncio.create_task(self._forward_results(conn))

        # Enviar solicitud de inicio
        start_request = {
            "header": {
                "namespace": "SpeechTranscriber",
                "name": "StartTranscription",
                "status": 20000000,
                "message_id": uuid.uuid4().hex,
                "task_id": self.task_id,
                "status_text": "Gateway:SUCCESS:Success.",
                "appkey": self.appkey
            },
            "payload": {
                "format": "pcm",
                "sample_rate": 16000,
                "enable_intermediate_result": True,
                "enable_punctuation_prediction": True,
                "enable_inverse_text_normalization": True,
                "max_sentence_silence": self.max_sentence_silence,
                "enable_voice_detection": False,
            }
        }
        await self.asr_ws.send(json.dumps(start_request, ensure_ascii=False))
        logger.bind(tag=TAG).debug("Solicitud de inicio enviada, esperando preparación del servidor...")

    async def _forward_results(self, conn):
        """Reenviar resultados de reconocimiento"""
        try:
            while self.asr_ws and not conn.stop_event.is_set():
                try:
                    response = await asyncio.wait_for(self.asr_ws.recv(), timeout=1.0)
                    result = json.loads(response)
                    
                    header = result.get("header", {})
                    payload = result.get("payload", {})
                    message_name = header.get("name", "")
                    status = header.get("status", 0)
                    
                    if status != 20000000:
                        if status in [40000004, 40010004]:  # Timeout de conexión o cliente desconectado
                            logger.bind(tag=TAG).warning(f"Problema de conexión, código de estado: {status}")
                            break
                        elif status in [40270002, 40270003]:  # Problema de audio
                            logger.bind(tag=TAG).warning(f"Problema de procesamiento de audio, código de estado: {status}")
                            continue
                        else:
                            logger.bind(tag=TAG).error(f"Error de reconocimiento, código de estado: {status}, mensaje: {header.get('status_text', '')}")
                            continue

                    # Recibir TranscriptionStarted indica que el servidor está listo para recibir datos de audio
                    if message_name == "TranscriptionStarted":
                        self.server_ready = True
                        logger.bind(tag=TAG).debug("Servidor listo, comenzando a enviar audio en caché...")

                        # Enviar audio en caché
                        if conn.asr_audio:
                            for cached_audio in conn.asr_audio[-10:]:
                                try:
                                    pcm_frame = self.decoder.decode(cached_audio, 960)
                                    await self.asr_ws.send(pcm_frame)
                                except Exception as e:
                                    logger.bind(tag=TAG).warning(f"Error al enviar audio en caché: {e}")
                                    break
                        continue

                    if message_name == "TranscriptionResultChanged":
                        # Resultado intermedio
                        text = payload.get("result", "")
                        if text:
                            self.text = text
                    elif message_name == "SentenceEnd":
                        # Resultado final
                        text = payload.get("result", "")
                        if text:
                            self.text = text
                            conn.reset_vad_states()
                            # Pasar datos de audio en caché
                            audio_data = getattr(conn, 'asr_audio_for_voiceprint', [])
                            await self.handle_voice_stop(conn, audio_data)
                            # Vaciar caché
                            conn.asr_audio_for_voiceprint = []
                            break
                    elif message_name == "TranscriptionCompleted":
                        # Reconocimiento completado
                        self.is_processing = False
                        break
                        
                except asyncio.TimeoutError:
                    continue
                except websockets.exceptions.ConnectionClosed:
                    break
                except Exception as e:
                    logger.bind(tag=TAG).error(f"Error al procesar resultado: {str(e)}")
                    break

        except Exception as e:
            logger.bind(tag=TAG).error(f"Error al reenviar resultado: {str(e)}")
        finally:
            await self._cleanup(conn)

    async def _cleanup(self, conn):
        """Limpiar recursos"""
        logger.bind(tag=TAG).debug(f"Iniciando limpieza de sesión ASR | Estado actual: processing={self.is_processing}, server_ready={self.server_ready}")

        # Limpiar caché de audio de la conexión
        if conn and hasattr(conn, 'asr_audio_for_voiceprint'):
            conn.asr_audio_for_voiceprint = []
        
        # Determinar si es necesario enviar solicitud de terminación
        should_stop = self.is_processing or self.server_ready

        # Enviar solicitud de detener reconocimiento
        if self.asr_ws and should_stop:
            try:
                stop_msg = {
                    "header": {
                        "namespace": "SpeechTranscriber",
                        "name": "StopTranscription",
                        "status": 20000000,
                        "message_id": uuid.uuid4().hex,
                        "task_id": self.task_id,
                        "status_text": "Client:Stop",
                        "appkey": self.appkey
                    }
                }
                logger.bind(tag=TAG).debug("Enviando solicitud de terminación ASR")
                await self.asr_ws.send(json.dumps(stop_msg, ensure_ascii=False))
                await asyncio.sleep(0.1)
                logger.bind(tag=TAG).debug("Solicitud de terminación ASR enviada")
            except Exception as e:
                logger.bind(tag=TAG).error(f"Error al enviar solicitud de terminación ASR: {e}")

        # Reiniciar estado (después de enviar solicitud de terminación)
        self.is_processing = False
        self.server_ready = False
        logger.bind(tag=TAG).debug("Estado ASR reiniciado")

        # Limpiar tareas
        if self.forward_task and not self.forward_task.done():
            self.forward_task.cancel()
            try:
                await asyncio.wait_for(self.forward_task, timeout=1.0)
            except Exception as e:
                logger.bind(tag=TAG).debug(f"Excepción al cancelar forward_task: {e}")
            finally:
                self.forward_task = None

        # Cerrar conexión
        if self.asr_ws:
            try:
                logger.bind(tag=TAG).debug("Cerrando conexión WebSocket")
                await asyncio.wait_for(self.asr_ws.close(), timeout=2.0)
                logger.bind(tag=TAG).debug("Conexión WebSocket cerrada")
            except Exception as e:
                logger.bind(tag=TAG).error(f"Error al cerrar conexión WebSocket: {e}")
            finally:
                self.asr_ws = None

        logger.bind(tag=TAG).debug("Limpieza de sesión ASR completada")

    async def speech_to_text(self, opus_data, session_id, audio_format):
        """Obtener resultado de reconocimiento"""
        result = self.text
        self.text = ""
        return result, None

    async def close(self):
        """Cerrar recursos"""
        await self._cleanup()
