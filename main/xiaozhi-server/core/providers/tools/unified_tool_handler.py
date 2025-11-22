"""Manejador unificado de herramientas"""

import json
from typing import Dict, List, Any, Optional
from config.logger import setup_logging
from plugins_func.loadplugins import auto_import_modules

from .base import ToolType
from plugins_func.register import Action, ActionResponse
from .unified_tool_manager import ToolManager
from .server_plugins import ServerPluginExecutor
from .server_mcp import ServerMCPExecutor
from .device_iot import DeviceIoTExecutor
from .device_mcp import DeviceMCPExecutor
from .mcp_endpoint import MCPEndpointExecutor


class UnifiedToolHandler:
    """Manejador unificado de herramientas"""

    def __init__(self, conn):
        self.conn = conn
        self.config = conn.config
        self.logger = setup_logging()

        # Crear gestor de herramientas
        self.tool_manager = ToolManager(conn)

        # Crear ejecutores de cada tipo
        self.server_plugin_executor = ServerPluginExecutor(conn)
        self.server_mcp_executor = ServerMCPExecutor(conn)
        self.device_iot_executor = DeviceIoTExecutor(conn)
        self.device_mcp_executor = DeviceMCPExecutor(conn)
        self.mcp_endpoint_executor = MCPEndpointExecutor(conn)

        # Registrar ejecutores
        self.tool_manager.register_executor(
            ToolType.SERVER_PLUGIN, self.server_plugin_executor
        )
        self.tool_manager.register_executor(
            ToolType.SERVER_MCP, self.server_mcp_executor
        )
        self.tool_manager.register_executor(
            ToolType.DEVICE_IOT, self.device_iot_executor
        )
        self.tool_manager.register_executor(
            ToolType.DEVICE_MCP, self.device_mcp_executor
        )
        self.tool_manager.register_executor(
            ToolType.MCP_ENDPOINT, self.mcp_endpoint_executor
        )

        # Bandera de inicialización
        self.finish_init = False

    async def _initialize(self):
        """Inicialización asíncrona"""
        try:
            # Importar automáticamente módulos de plugins
            auto_import_modules("plugins_func.functions")

            # Inicializar servidor MCP
            await self.server_mcp_executor.initialize()

            # Inicializar punto de acceso MCP
            await self._initialize_mcp_endpoint()

            # Inicializar Home Assistant (si es necesario)
            self._initialize_home_assistant()

            self.finish_init = True
            self.logger.debug("Inicialización del manejador unificado de herramientas completada")

            # Mostrar lista de todas las herramientas soportadas actualmente
            self.current_support_functions()

        except Exception as e:
            self.logger.error(f"Inicialización del manejador unificado de herramientas falló: {e}")

    async def _initialize_mcp_endpoint(self):
        """Inicializar punto de acceso MCP"""
        try:
            from .mcp_endpoint import connect_mcp_endpoint

            # Obtener URL del punto de acceso MCP desde la configuración
            mcp_endpoint_url = self.config.get("mcp_endpoint", "")

            if (
                mcp_endpoint_url
                and "你的" not in mcp_endpoint_url
                and mcp_endpoint_url != "null"
            ):
                self.logger.info(f"Ejecutando inicialización del punto de acceso MCP: {mcp_endpoint_url}")
                mcp_endpoint_client = await connect_mcp_endpoint(
                    mcp_endpoint_url, self.conn
                )

                if mcp_endpoint_client:
                    # Guardar el cliente del punto de acceso MCP en el objeto de conexión
                    self.conn.mcp_endpoint_client = mcp_endpoint_client
                    self.logger.info("Punto de acceso MCP inicializado exitosamente")
                else:
                    self.logger.warning("Inicialización del punto de acceso MCP falló")

        except Exception as e:
            self.logger.error(f"Inicialización del punto de acceso MCP falló: {e}")

    def _initialize_home_assistant(self):
        """Inicializar prompts de Home Assistant"""
        try:
            from plugins_func.functions.hass_init import append_devices_to_prompt

            append_devices_to_prompt(self.conn)
        except ImportError:
            pass  # Ignorar error de importación
        except Exception as e:
            self.logger.error(f"Inicialización de Home Assistant falló: {e}")

    def get_functions(self) -> List[Dict[str, Any]]:
        """Obtener descripciones de funciones de todas las herramientas"""
        return self.tool_manager.get_function_descriptions()

    def current_support_functions(self) -> List[str]:
        """Obtener lista de nombres de funciones soportadas actualmente"""
        func_names = self.tool_manager.get_supported_tool_names()
        self.logger.info(f"Lista de funciones actualmente soportadas: {func_names}")
        return func_names

    def upload_functions_desc(self):
        """Actualizar lista de descripciones de funciones"""
        self.tool_manager.refresh_tools()
        self.logger.info("Lista de descripciones de funciones actualizada")

    def has_tool(self, tool_name: str) -> bool:
        """Verificar si existe una herramienta específica"""
        return self.tool_manager.has_tool(tool_name)

    async def handle_llm_function_call(
        self, conn, function_call_data: Dict[str, Any]
    ) -> Optional[ActionResponse]:
        """Procesar llamadas a funciones del LLM"""
        try:
            # Procesar múltiples llamadas a funciones
            if "function_calls" in function_call_data:
                responses = []
                for call in function_call_data["function_calls"]:
                    result = await self.tool_manager.execute_tool(
                        call["name"], call.get("arguments", {})
                    )
                    responses.append(result)
                return self._combine_responses(responses)

            # Procesar llamada a función única
            function_name = function_call_data["name"]
            arguments = function_call_data.get("arguments", {})

            # Si arguments es una cadena, intentar parsear como JSON
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments) if arguments else {}
                except json.JSONDecodeError:
                    self.logger.error(f"No se pueden parsear los parámetros de la función: {arguments}")
                    return ActionResponse(
                        action=Action.ERROR,
                        response="No se pueden parsear los parámetros de la función",
                    )

            self.logger.debug(f"Llamando función: {function_name}, parámetros: {arguments}")

            # Ejecutar llamada a herramienta
            result = await self.tool_manager.execute_tool(function_name, arguments)
            return result

        except Exception as e:
            self.logger.error(f"Error en el procesamiento de function call: {e}")
            return ActionResponse(action=Action.ERROR, response=str(e))

    def _combine_responses(self, responses: List[ActionResponse]) -> ActionResponse:
        """Combinar respuestas de múltiples llamadas a funciones"""
        if not responses:
            return ActionResponse(action=Action.NONE, response="Sin respuesta")

        # Si hay algún error, devolver el primer error
        for response in responses:
            if response.action == Action.ERROR:
                return response

        # Combinar todas las respuestas exitosas
        contents = []
        responses_text = []

        for response in responses:
            if response.content:
                contents.append(response.content)
            if response.response:
                responses_text.append(response.response)

        # Determinar el tipo de acción final
        final_action = Action.RESPONSE
        for response in responses:
            if response.action == Action.REQLLM:
                final_action = Action.REQLLM
                break

        return ActionResponse(
            action=final_action,
            result="; ".join(contents) if contents else None,
            response="; ".join(responses_text) if responses_text else None,
        )

    async def register_iot_tools(self, descriptors: List[Dict[str, Any]]):
        """Registrar herramientas de dispositivos IoT"""
        self.device_iot_executor.register_iot_tools(descriptors)
        self.tool_manager.refresh_tools()
        self.logger.info(f"Registradas {len(descriptors)} herramientas de dispositivos IoT")

    def get_tool_statistics(self) -> Dict[str, int]:
        """Obtener estadísticas de herramientas"""
        return self.tool_manager.get_tool_statistics()

    async def cleanup(self):
        """Limpiar recursos"""
        try:
            await self.server_mcp_executor.cleanup()

            # Limpiar conexión del punto de acceso MCP
            if (
                hasattr(self.conn, "mcp_endpoint_client")
                and self.conn.mcp_endpoint_client
            ):
                await self.conn.mcp_endpoint_client.close()

            self.logger.info("Limpieza del manejador de herramientas completada")
        except Exception as e:
            self.logger.error(f"Limpieza del manejador de herramientas falló: {e}")
