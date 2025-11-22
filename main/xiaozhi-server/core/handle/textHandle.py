from core.handle.textMessageHandlerRegistry import TextMessageHandlerRegistry
from core.handle.textMessageProcessor import TextMessageProcessor

TAG = __name__

# 全局procesamiento器注册表
message_registry = TextMessageHandlerRegistry()

# 创建全局mensajeprocesamiento器实例
message_processor = TextMessageProcessor(message_registry)

async def handleTextMessage(conn, message):
    """procesamiento文本mensaje"""
    await message_processor.process_message(conn, message)
