from abc import ABC, abstractmethod
from config.logger import setup_logging

TAG = __name__
logger = setup_logging()

class LLMProviderBase(ABC):
    @abstractmethod
    def response(self, session_id, dialogue):
        """Generador de respuestas LLM"""
        pass

    def response_no_stream(self, system_prompt, user_prompt, **kwargs):
        try:
            # Construir formato de diálogo
            dialogue = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
            result = ""
            for part in self.response("", dialogue, **kwargs):
                result += part
            return result

        except Exception as e:
            logger.bind(tag=TAG).error(f"Error en la generación de respuesta Ollama: {e}")
            return "【Servicio LLM respondió con error】"
    
    def response_with_functions(self, session_id, dialogue, functions=None):
        """
        Implementación predeterminada para llamadas a funciones (streaming)
        Esto debe ser sobrescrito por proveedores que soporten llamadas a funciones

        Retorna: generador que produce tokens de texto o un token especial de llamada a función
        """
        # Para proveedores que no soportan funciones, solo retornar respuesta regular
        for token in self.response(session_id, dialogue):
            yield token, None

