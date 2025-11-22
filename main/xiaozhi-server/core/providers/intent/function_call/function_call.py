from ..base import IntentProviderBase
from typing import List, Dict
from config.logger import setup_logging

TAG = __name__
logger = setup_logging()


class IntentProvider(IntentProviderBase):
    async def detect_intent(self, conn, dialogue_history: List[Dict], text: str) -> str:
        """
        Implementación predeterminada de reconocimiento de intención, siempre devuelve continuar conversación
        Args:
            dialogue_history: Lista de historial de diálogo
            text: Registro de conversación actual
        Returns:
            Devuelve fijo "continuar conversación"
        """
        logger.bind(tag=TAG).debug(
            "Usando functionCallProvider, siempre devuelve continuar conversación"
        )
        return '{"function_call": {"name": "continue_chat"}}'
