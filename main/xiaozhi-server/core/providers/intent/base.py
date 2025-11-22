from abc import ABC, abstractmethod
from typing import List, Dict
from config.logger import setup_logging

TAG = __name__
logger = setup_logging()


class IntentProviderBase(ABC):
    def __init__(self, config):
        self.config = config

    def set_llm(self, llm):
        self.llm = llm
        # Obtener información del nombre y tipo del modelo
        model_name = getattr(llm, "model_name", str(llm.__class__.__name__))
        # Registrar log detallado
        logger.bind(tag=TAG).info(f"Configuración LLM para reconocimiento de intención: {model_name}")

    @abstractmethod
    async def detect_intent(self, conn, dialogue_history: List[Dict], text: str) -> str:
        """
        Detecta la intención de la última frase del usuario
        Args:
            dialogue_history: Lista de historial de diálogo, cada registro contiene role y content
        Returns:
            Devuelve la intención reconocida, en el formato:
            - "continuar conversación"
            - "finalizar conversación"
            - "reproducir música nombre_canción" o "reproducir música aleatoria"
            - "consultar clima nombre_lugar" o "consultar clima [ubicación actual]"
        """
        pass
