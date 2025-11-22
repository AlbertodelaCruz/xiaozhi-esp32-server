import sys
import uuid
import signal
import asyncio
from aioconsole import ainput
from config.settings import load_config
from config.logger import setup_logging
from core.utils.util import get_local_ip, validate_mcp_endpoint
from core.http_server import SimpleHttpServer
from core.websocket_server import WebSocketServer
from core.utils.util import check_ffmpeg_installed

TAG = __name__
logger = setup_logging()


async def wait_for_exit() -> None:
    """
    Bloquea hasta recibir Ctrl‑C / SIGTERM.
    - Unix: usa add_signal_handler
    - Windows: depende de KeyboardInterrupt
    """
    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    if sys.platform != "win32":  # Unix / macOS
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop_event.set)
        await stop_event.wait()
    else:
        # Windows: espera un Future que nunca se completa,
        # permite que KeyboardInterrupt se propague a asyncio.run, eliminando el bloqueo de salida del proceso causado por hilos heredados
        try:
            await asyncio.Future()
        except KeyboardInterrupt:  # Ctrl‑C
            pass


async def monitor_stdin():
    """Monitorea la entrada estándar, consume las teclas Enter"""
    while True:
        await ainput()  # Espera entrada asíncrona, consume Enter


async def main():
    check_ffmpeg_installed()
    config = load_config()

    # Prioridad de auth_key: archivo de configuración server.auth_key > manager-api.secret > generación automática
    # auth_key se usa para autenticación JWT, como autenticación JWT de la interfaz de análisis visual, generación de token de interfaz OTA y autenticación websocket
    # Obtener auth_key del archivo de configuración
    auth_key = config["server"].get("auth_key", "")

    # Verificar auth_key, si es inválido intenta usar manager-api.secret
    if not auth_key or len(auth_key) == 0 or "你" in auth_key:
        auth_key = config.get("manager-api", {}).get("secret", "")
        # Verificar secret, si es inválido genera una clave aleatoria
        if not auth_key or len(auth_key) == 0 or "你" in auth_key:
            auth_key = str(uuid.uuid4().hex)
    
    config["server"]["auth_key"] = auth_key

    # Agregar tarea de monitoreo de stdin
    stdin_task = asyncio.create_task(monitor_stdin())

    # Iniciar servidor WebSocket
    ws_server = WebSocketServer(config)
    ws_task = asyncio.create_task(ws_server.start())
    # Iniciar servidor HTTP simple
    ota_server = SimpleHttpServer(config)
    ota_task = asyncio.create_task(ota_server.start())

    read_config_from_api = config.get("read_config_from_api", False)
    port = int(config["server"].get("http_port", 8003))
    if not read_config_from_api:
        logger.bind(tag=TAG).info(
            "La interfaz OTA es\t\thttp://{}:{}/xiaozhi/ota/",
            get_local_ip(),
            port,
        )
    logger.bind(tag=TAG).info(
        "La interfaz de análisis visual es\thttp://{}:{}/mcp/vision/explain",
        get_local_ip(),
        port,
    )
    mcp_endpoint = config.get("mcp_endpoint", None)
    if mcp_endpoint is not None and "你" not in mcp_endpoint:
        # Validar formato del punto de acceso MCP
        if validate_mcp_endpoint(mcp_endpoint):
            logger.bind(tag=TAG).info("El punto de acceso MCP es\t{}", mcp_endpoint)
            # Convertir la dirección del punto de entrada MCP al punto de llamada
            mcp_endpoint = mcp_endpoint.replace("/mcp/", "/call/")
            config["mcp_endpoint"] = mcp_endpoint
        else:
            logger.bind(tag=TAG).error("El punto de acceso MCP no cumple con las especificaciones")
            config["mcp_endpoint"] = "你的接入点 websocket地址"

    # Obtener configuración de WebSocket, usa valores predeterminados seguros
    websocket_port = 8000
    server_config = config.get("server", {})
    if isinstance(server_config, dict):
        websocket_port = int(server_config.get("port", 8000))

    logger.bind(tag=TAG).info(
        "La dirección Websocket es\tws://{}:{}/xiaozhi/v1/",
        get_local_ip(),
        websocket_port,
    )

    logger.bind(tag=TAG).info(
        "=======La dirección anterior es del protocolo websocket, no acceder desde navegador======="
    )
    logger.bind(tag=TAG).info(
        "Si desea probar websocket, use el navegador Google Chrome para abrir test_page.html del directorio test"
    )
    logger.bind(tag=TAG).info(
        "=============================================================\n"
    )

    try:
        await wait_for_exit()  # Bloquea hasta recibir señal de salida
    except asyncio.CancelledError:
        print("Tarea cancelada, limpiando recursos...")
    finally:
        # Cancelar todas las tareas (punto de corrección clave)
        stdin_task.cancel()
        ws_task.cancel()
        if ota_task:
            ota_task.cancel()

        # Esperar terminación de tareas (debe incluir timeout)
        await asyncio.wait(
            [stdin_task, ws_task, ota_task] if ota_task else [stdin_task, ws_task],
            timeout=3.0,
            return_when=asyncio.ALL_COMPLETED,
        )
        print("Servidor cerrado, programa finalizado.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Interrupción manual, programa terminado.")
