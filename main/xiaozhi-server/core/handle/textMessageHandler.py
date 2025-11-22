from abc import abstractmethod, ABC
from typing import Dict, Any

from core.handle.textMessageType import TextMessageType

TAG = __name__


class TextMessageHandler(ABC):
    """mensajeprocesamiento器抽象基类"""

    @abstractmethod
    async def handle(self, conn, msg_json: Dict[str, Any]) -> None:
        """procesamientomensaje的抽象方法"""
        pass

    @property
    @abstractmethod
    def message_type(self) -> TextMessageType:
        """返回procesamiento的mensaje类型"""
        pass
