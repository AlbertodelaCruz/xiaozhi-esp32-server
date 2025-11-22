import asyncio
import json

import websockets
from config.logger import setup_logging
from core.connection import ConnectionHandler
from config.config_loader import get_config_from_api
from core.auth import AuthManager, AuthenticationError
from core.utils.modules_initialize import initialize_modules
from core.utils.util import check_vad_update, check_asr_update

TAG = __name__


class WebSocketServer:
    def __init__(self, config: dict):
        self.config = config
        self.logger = setup_logging()
        self.config_lock = asyncio.Lock()
        modules = initialize_modules(
            self.logger,
            self.config,
            "VAD" in self.config["selected_module"],
            "ASR" in self.config["selected_module"],
            "LLM" in self.config["selected_module"],
            False,
            "Memory" in self.config["selected_module"],
            "Intent" in self.config["selected_module"],
        )
        self._vad = modules["vad"] if "vad" in modules else None
        self._asr = modules["asr"] if "asr" in modules else None
        self._llm = modules["llm"] if "llm" in modules else None
        self._intent = modules["intent"] if "intent" in modules else None
        self._memory = modules["memory"] if "memory" in modules else None

        auth_config = self.config["server"].get("auth", {})
        self.auth_enable = auth_config.get("enabled", False)
        # Lista blanca de dispositivos
        self.allowed_devices = set(auth_config.get("allowed_devices", []))
        secret_key = self.config["server"]["auth_key"]
        expire_seconds = auth_config.get("expire_seconds", None)
        self.auth = AuthManager(secret_key=secret_key, expire_seconds=expire_seconds)

    async def start(self):
        server_config = self.config["server"]
        host = server_config.get("ip", "0.0.0.0")
        port = int(server_config.get("port", 8000))

        async with websockets.serve(
            self._handle_connection, host, port, process_request=self._http_response
        ):
            await asyncio.Future()

    async def _handle_connection(self, websocket):
        headers = dict(websocket.request.headers)
        if headers.get("device-id", None) is None:
            # Intentar obtener device-id de los parámetros de consulta de la URL
            from urllib.parse import parse_qs, urlparse

            # Obtener la ruta de la solicitud WebSocket
            request_path = websocket.request.path
            if not request_path:
                self.logger.bind(tag=TAG).error("No se puede obtener la ruta de la solicitud")
                await websocket.close()
                return
            parsed_url = urlparse(request_path)
            query_params = parse_qs(parsed_url.query)
            if "device-id" not in query_params:
                await websocket.send("Puerto normal, para probar la conexión, use test_page.html")
                await websocket.close()
                return
            else:
                websocket.request.headers["device-id"] = query_params["device-id"][0]
            if "client-id" in query_params:
                websocket.request.headers["client-id"] = query_params["client-id"][0]
            if "authorization" in query_params:
                websocket.request.headers["authorization"] = query_params[
                    "authorization"
                ][0]

        """Procesa nueva conexión, crea un ConnectionHandler independiente cada vez"""
        # Primero autenticación, luego establecer conexión
        try:
            await self._handle_auth(websocket)
        except AuthenticationError:
            await websocket.send("Autenticación fallida")
            await websocket.close()
            return
        # Pasar la instancia actual del servidor al crear ConnectionHandler
        handler = ConnectionHandler(
            self.config,
            self._vad,
            self._asr,
            self._llm,
            self._memory,
            self._intent,
            self,  # 传入server实例
        )
        try:
            await handler.handle_connection(websocket)
        except Exception as e:
            self.logger.bind(tag=TAG).error(f"Error al procesar conexión: {e}")
        finally:
            # 强制关闭连接（如果还没有关闭的话）
            try:
                # Verificar estado de WebSocket de forma segura y cerrar
                if hasattr(websocket, "closed") and not websocket.closed:
                    await websocket.close()
                elif hasattr(websocket, "state") and websocket.state.name != "CLOSED":
                    await websocket.close()
                else:
                    # Si no tiene atributo closed, intentar cerrar directamente
                    await websocket.close()
            except Exception as close_error:
                self.logger.bind(tag=TAG).error(
                    f"Error al forzar cierre de conexión en el servidor: {close_error}"
                )

    async def _http_response(self, websocket, request_headers):
        # Verificar si es una solicitud de actualización WebSocket
        if request_headers.headers.get("connection", "").lower() == "upgrade":
            # Si es solicitud WebSocket, devolver None para permitir continuación del handshake
            return None
        else:
            # Si es solicitud HTTP normal, devolver "server is running"
            return websocket.respond(200, "Server is running\n")

    async def update_config(self) -> bool:
        """Actualiza configuración del servidor y reinicializa componentes

        Returns:
            bool: Si la actualización fue exitosa
        """
        try:
            async with self.config_lock:
                # Volver a obtener configuración
                new_config = get_config_from_api(self.config)
                if new_config is None:
                    self.logger.bind(tag=TAG).error("Error al obtener nueva configuración")
                    return False
                self.logger.bind(tag=TAG).info(f"Nueva configuración obtenida exitosamente")
                # Verificar si los tipos VAD y ASR necesitan actualización
                update_vad = check_vad_update(self.config, new_config)
                update_asr = check_asr_update(self.config, new_config)
                self.logger.bind(tag=TAG).info(
                    f"Verificar si tipos VAD y ASR necesitan actualización: {update_vad} {update_asr}"
                )
                # Actualizar configuración
                self.config = new_config
                # Reinicializar componentes
                modules = initialize_modules(
                    self.logger,
                    new_config,
                    update_vad,
                    update_asr,
                    "LLM" in new_config["selected_module"],
                    False,
                    "Memory" in new_config["selected_module"],
                    "Intent" in new_config["selected_module"],
                )

                # Actualizar instancias de componentes
                if "vad" in modules:
                    self._vad = modules["vad"]
                if "asr" in modules:
                    self._asr = modules["asr"]
                if "llm" in modules:
                    self._llm = modules["llm"]
                if "intent" in modules:
                    self._intent = modules["intent"]
                if "memory" in modules:
                    self._memory = modules["memory"]
                self.logger.bind(tag=TAG).info(f"Tarea de actualización de configuración completada")
                return True
        except Exception as e:
            self.logger.bind(tag=TAG).error(f"Error al actualizar configuración del servidor: {str(e)}")
            return False

    async def _handle_auth(self, websocket):
        # Primero autenticación, luego establecer conexión
        if self.auth_enable:
            headers = dict(websocket.request.headers)
            device_id = headers.get("device-id", None)
            client_id = headers.get("client-id", None)
            if self.allowed_devices and device_id in self.allowed_devices:
                # Si pertenece a dispositivos en lista blanca, no verificar token, permitir paso directo
                return
            else:
                # De lo contrario verificar token
                token = headers.get("authorization", "")
                if token.startswith("Bearer "):
                    token = token[7:]  # Eliminar prefijo 'Bearer '
                else:
                    raise AuthenticationError("Missing or invalid Authorization header")
                # Realizar autenticación
                auth_success = self.auth.verify_token(
                    token, client_id=client_id, username=device_id
                )
                if not auth_success:
                    raise AuthenticationError("Invalid token")
