import json

from core.handle.textMessageHandlerRegistry import TextMessageHandlerRegistry

TAG = __name__


class TextMessageProcessor:
    """Clase principal del procesador de mensajes"""

    def __init__(self, registry: TextMessageHandlerRegistry):
        self.registry = registry

    async def process_message(self, conn, message: str) -> None:
        """Punto de entrada principal para procesar mensajes"""
        try:
            # Parsear mensaje JSON
            msg_json = json.loads(message)

            # Procesar mensaje JSON
            if isinstance(msg_json, dict):
                message_type = msg_json.get("type")

                # Registrar en el log
                conn.logger.bind(tag=TAG).info(f"Mensaje recibido tipo {message_type}: {message}")

                # Obtener y ejecutar procesador
                handler = self.registry.get_handler(message_type)
                if handler:
                    await handler.handle(conn, msg_json)
                else:
                    conn.logger.bind(tag=TAG).error(f"Mensaje recibido de tipo desconocido: {message}")
            # Procesar mensajes numéricos puros
            elif isinstance(msg_json, int):
                conn.logger.bind(tag=TAG).info(f"Mensaje numérico recibido: {message}")
                await conn.websocket.send(message)

        except json.JSONDecodeError:
            # Reenviar directamente mensajes no-JSON
            conn.logger.bind(tag=TAG).error(f"Error al parsear mensaje: {message}")
            await conn.websocket.send(message)
