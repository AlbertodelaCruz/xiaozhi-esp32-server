from config.logger import setup_logging
from http import HTTPStatus
import dashscope
from dashscope import Application
from core.providers.llm.base import LLMProviderBase
from core.utils.util import check_model_key
import time

TAG = __name__
logger = setup_logging()


class LLMProvider(LLMProviderBase):
    def __init__(self, config):
        self.api_key = config["api_key"]
        self.app_id = config["app_id"]
        self.base_url = config.get("base_url")
        self.is_No_prompt = config.get("is_no_prompt")
        self.memory_id = config.get("ali_memory_id")
        self.streaming_chunk_size = config.get("streaming_chunk_size", 3)  # Número de caracteres retornados en cada chunk de streaming
        check_model_key("AliBLLLM", self.api_key)

    def response(self, session_id, dialogue):
        try:
            # Procesar dialogue
            if self.is_No_prompt:
                dialogue.pop(0)
                logger.bind(tag=TAG).debug(
                    f"【Servicio API Alibaba Bailian】dialogue procesado: {dialogue}"
                )

            # Construir parámetros de llamada
            call_params = {
                "api_key": self.api_key,
                "app_id": self.app_id,
                "session_id": session_id,
                "messages": dialogue,
                # Habilitar streaming nativo del SDK
                "stream": True,
            }
            if self.memory_id != False:
                # Bailian memory requiere parámetro prompt
                prompt = dialogue[-1].get("content")
                call_params["memory_id"] = self.memory_id
                call_params["prompt"] = prompt
                logger.bind(tag=TAG).debug(
                    f"【Servicio API Alibaba Bailian】prompt procesado: {prompt}"
                )

            # Opcionalmente establecer URL base de API personalizada (ignorar si está configurado como URL de modo compatible)
            if self.base_url and ("/api/" in self.base_url):
                dashscope.base_http_api_url = self.base_url

            responses = Application.call(**call_params)

            # Procesamiento streaming (SDK retorna objeto iterable cuando stream=True; de lo contrario retorna objeto de respuesta única)
            logger.bind(tag=TAG).debug(
                f"【Servicio API Alibaba Bailian】parámetros construidos: {dict(call_params, api_key='***')}"
            )

            last_text = ""
            try:
                for resp in responses:
                    if resp.status_code != HTTPStatus.OK:
                        logger.bind(tag=TAG).error(
                            f"code={resp.status_code}, message={resp.message}, consultar documentación: https://help.aliyun.com/zh/model-studio/developer-reference/error-code"
                        )
                        continue
                    current_text = getattr(getattr(resp, "output", None), "text", None)
                    if current_text is None:
                        continue
                    # SDK streaming es sobrescritura incremental, calcular salida diferencial
                    if len(current_text) >= len(last_text):
                        delta = current_text[len(last_text):]
                    else:
                        # Evitar retroceso ocasional
                        delta = current_text
                    if delta:
                        yield delta
                    last_text = current_text
            except TypeError:
                # Fallback no-streaming (retorno único)
                if responses.status_code != HTTPStatus.OK:
                    logger.bind(tag=TAG).error(
                        f"code={responses.status_code}, message={responses.message}, consultar documentación: https://help.aliyun.com/zh/model-studio/developer-reference/error-code"
                    )
                    yield "【Servicio API Alibaba Bailian respondió con error】"
                else:
                    full_text = getattr(getattr(responses, "output", None), "text", "")
                    logger.bind(tag=TAG).info(
                        f"【Servicio API Alibaba Bailian】longitud de respuesta completa: {len(full_text)}"
                    )
                    for i in range(0, len(full_text), self.streaming_chunk_size):
                        chunk = full_text[i:i + self.streaming_chunk_size]
                        if chunk:
                            yield chunk

        except Exception as e:
            logger.bind(tag=TAG).error(f"【Servicio API Alibaba Bailian】error en respuesta: {e}")
            yield "【Servicio LLM respondió con error】"

    def response_with_functions(self, session_id, dialogue, functions=None):
        # Alibaba Bailian actualmente no soporta function call nativo. Para mantener compatibilidad, aquí se retrocede a salida de texto streaming normal.
        # La capa superior consumirá en forma (content, tool_calls), aquí siempre retorna (token, None)
        logger.bind(tag=TAG).warning(
            "Alibaba Bailian no implementa function call nativo, retrocediendo a salida streaming de texto puro"
        )
        for token in self.response(session_id, dialogue):
            yield token, None
