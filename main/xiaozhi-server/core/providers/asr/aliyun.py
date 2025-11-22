import http.client
import json
import asyncio
from typing import Optional, Tuple, List
import os
import uuid
import hmac
import hashlib
import base64
import requests
from urllib import parse
import time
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
        # Construir cadena de solicitud normalizada
        query_string = AccessToken._encode_dict(parameters)
        # print('规范化的solicitud字符串: %s' % query_string)
        # Construir cadena a firmar
        string_to_sign = (
            "GET"
            + "&"
            + AccessToken._encode_text("/")
            + "&"
            + AccessToken._encode_text(query_string)
        )
        # print('待签名的字符串: %s' % string_to_sign)
        # Calcular firma
        secreted_string = hmac.new(
            bytes(access_key_secret + "&", encoding="utf-8"),
            bytes(string_to_sign, encoding="utf-8"),
            hashlib.sha1,
        ).digest()
        signature = base64.b64encode(secreted_string)
        # print('签名: %s' % signature)
        # Realizar codificación URL
        signature = AccessToken._encode_text(signature)
        # print('URL编码后的签名: %s' % signature)
        # Llamar al servicio
        full_url = "http://nls-meta.cn-shanghai.aliyuncs.com/?Signature=%s&%s" % (
            signature,
            query_string,
        )
        # print('url: %s' % full_url)
        # Enviar solicitud HTTP GET
        response = requests.get(full_url)
        if response.ok:
            root_obj = response.json()
            key = "Token"
            if key in root_obj:
                token = root_obj[key]["Id"]
                expire_time = root_obj[key]["ExpireTime"]
                return token, expire_time
        # print(response.text)
        return None, None


class ASRProvider(ASRProviderBase):
    def __init__(self, config: dict, delete_audio_file: bool):
        super().__init__()
        self.interface_type = InterfaceType.NON_STREAM
        """Inicialización ASR de Aliyun"""
        # Agregar lógica de validación de valores nulos
        self.access_key_id = config.get("access_key_id")
        self.access_key_secret = config.get("access_key_secret")

        self.app_key = config.get("appkey")
        self.host = "nls-gateway-cn-shanghai.aliyuncs.com"
        self.base_url = f"https://{self.host}/stream/v1/asr"
        self.sample_rate = 16000
        self.format = "wav"
        self.output_dir = config.get("output_dir", "./audio_output")
        self.delete_audio_file = delete_audio_file

        if self.access_key_id and self.access_key_secret:
            # Usar par de claves para generar token temporal
            self._refresh_token()
        else:
            # Usar directamente token de largo plazo pregenerado
            self.token = config.get("token")
            self.expire_time = None

        # Asegurar que existe directorio de salida
        os.makedirs(self.output_dir, exist_ok=True)

    def _refresh_token(self):
        """Refrescar Token y registrar tiempo de expiración"""
        if self.access_key_id and self.access_key_secret:
            self.token, expire_time_str = AccessToken.create_token(
                self.access_key_id, self.access_key_secret
            )
            if not expire_time_str:
                raise ValueError("No se puede obtener tiempo de expiración válido del Token")

            try:
                # Convertir uniformemente a procesamiento de cadena
                expire_str = str(expire_time_str).strip()

                if expire_str.isdigit():
                    expire_time = datetime.fromtimestamp(int(expire_str))
                else:
                    expire_time = datetime.strptime(expire_str, "%Y-%m-%dT%H:%M:%SZ")
                self.expire_time = expire_time.timestamp() - 60
            except Exception as e:
                raise ValueError(f"Formato de tiempo de expiración inválido: {expire_str}") from e

        else:
            self.expire_time = None

        if not self.token:
            raise ValueError("No se puede obtener Token de acceso válido")

    def _is_token_expired(self):
        """Verificar si el Token ha expirado"""
        if not self.expire_time:
            return False  # Token de largo plazo no expira
        # Agregar logs de depuración
        # current_time = time.time()
        # remaining = self.expire_time - current_time
        # print(f"Verificación expiración Token: tiempo actual {datetime.fromtimestamp(current_time)} | "
        #              f"tiempo expiración {datetime.fromtimestamp(self.expire_time)} | "
        #              f"restante {remaining:.2f}segundos")
        return time.time() > self.expire_time

    def _construct_request_url(self) -> str:
        """Construir URL de solicitud con parámetros"""
        request = f"{self.base_url}?appkey={self.app_key}"
        request += f"&format={self.format}"
        request += f"&sample_rate={self.sample_rate}"
        request += "&enable_punctuation_prediction=true"
        request += "&enable_inverse_text_normalization=true"
        request += "&enable_voice_detection=false"
        return request

    async def _send_request(self, pcm_data: bytes) -> Optional[str]:
        """Enviar solicitud al servicio ASR de Aliyun"""
        try:
            # Configurar cabeceras HTTP
            headers = {
                "X-NLS-Token": self.token,
                "Content-type": "application/octet-stream",
                "Content-Length": str(len(pcm_data)),
            }

            # Crear conexión y enviar solicitud
            conn = http.client.HTTPSConnection(self.host)
            request_url = self._construct_request_url()

            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: conn.request(
                    method="POST", url=request_url, body=pcm_data, headers=headers
                ),
            )

            # Obtener respuesta
            response = await loop.run_in_executor(None, conn.getresponse)
            body = await loop.run_in_executor(None, response.read)
            conn.close()

            # Analizar respuesta
            try:
                body_json = json.loads(body)
                status = body_json.get("status")

                if status == 20000000:
                    result = body_json.get("result", "")
                    logger.bind(tag=TAG).debug(f"Resultado ASR: {result}")
                    return result
                else:
                    logger.bind(tag=TAG).error(f"ASR falló, código de estado: {status}")
                    return None

            except ValueError:
                logger.bind(tag=TAG).error("La respuesta no está en formato JSON")
                return None

        except Exception as e:
            logger.bind(tag=TAG).error(f"Solicitud ASR falló: {e}", exc_info=True)
            return None

    async def speech_to_text(
        self, opus_data: List[bytes], session_id: str, audio_format="opus"
    ) -> Tuple[Optional[str], Optional[str]]:
        """Convierte datos de voz a texto"""
        if self._is_token_expired():
            logger.warning("Token ha expirado, refrescando automáticamente...")
            self._refresh_token()

        file_path = None
        try:
            # Decodificar Opus a PCM
            if audio_format == "pcm":
                pcm_data = opus_data
            else:
                pcm_data = self.decode_opus(opus_data)
            combined_pcm_data = b"".join(pcm_data)

            # Determinar si guardar como archivo WAV
            if self.delete_audio_file:
                pass
            else:
                file_path = self.save_audio_to_file(pcm_data, session_id)

            # Enviar solicitud y obtener texto
            text = await self._send_request(combined_pcm_data)

            if text:
                return text, file_path

            return "", file_path

        except Exception as e:
            logger.bind(tag=TAG).error(f"Reconocimiento de voz falló: {e}", exc_info=True)
            return "", file_path
