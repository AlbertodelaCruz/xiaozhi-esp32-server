"""Gestor unificado de herramientas"""

from typing import Dict, List, Optional, Any
from config.logger import setup_logging
from plugins_func.register import Action, ActionResponse
from .base import ToolType, ToolDefinition, ToolExecutor


class ToolManager:
    """Gestor unificado de herramientas, administra todos los tipos de herramientas"""

    def __init__(self, conn):
        self.conn = conn
        self.logger = setup_logging()
        self.executors: Dict[ToolType, ToolExecutor] = {}
        self._cached_tools: Optional[Dict[str, ToolDefinition]] = None
        self._cached_function_descriptions: Optional[List[Dict[str, Any]]] = None

    def register_executor(self, tool_type: ToolType, executor: ToolExecutor):
        """Registrar ejecutor de herramientas"""
        self.executors[tool_type] = executor
        self._invalidate_cache()
        self.logger.debug(f"Ejecutor de herramientas registrado: {tool_type.value}")

    def _invalidate_cache(self):
        """Invalidar caché"""
        self._cached_tools = None
        self._cached_function_descriptions = None

    def get_all_tools(self) -> Dict[str, ToolDefinition]:
        """Obtener todas las definiciones de herramientas"""
        if self._cached_tools is not None:
            return self._cached_tools

        all_tools = {}
        for tool_type, executor in self.executors.items():
            try:
                tools = executor.get_tools()
                for name, definition in tools.items():
                    if name in all_tools:
                        self.logger.warning(f"Conflicto de nombre de herramienta: {name}")
                    all_tools[name] = definition
            except Exception as e:
                self.logger.error(f"Error al obtener herramientas {tool_type.value}: {e}")

        self._cached_tools = all_tools
        return all_tools

    def get_function_descriptions(self) -> List[Dict[str, Any]]:
        """Obtener descripciones de funciones de todas las herramientas (formato OpenAI)"""
        if self._cached_function_descriptions is not None:
            return self._cached_function_descriptions

        descriptions = []
        tools = self.get_all_tools()
        for tool_definition in tools.values():
            descriptions.append(tool_definition.description)

        self._cached_function_descriptions = descriptions
        return descriptions

    def has_tool(self, tool_name: str) -> bool:
        """Verificar si existe la herramienta especificada"""
        tools = self.get_all_tools()
        return tool_name in tools

    def get_tool_type(self, tool_name: str) -> Optional[ToolType]:
        """Obtener tipo de herramienta"""
        tools = self.get_all_tools()
        tool_def = tools.get(tool_name)
        return tool_def.tool_type if tool_def else None

    async def execute_tool(
        self, tool_name: str, arguments: Dict[str, Any]
    ) -> ActionResponse:
        """Ejecutar llamada de herramienta"""
        try:
            # Buscar tipo de herramienta
            tool_type = self.get_tool_type(tool_name)
            if not tool_type:
                return ActionResponse(
                    action=Action.NOTFOUND,
                    response=f"La herramienta {tool_name} no existe",
                )

            # Obtener el ejecutor correspondiente
            executor = self.executors.get(tool_type)
            if not executor:
                return ActionResponse(
                    action=Action.ERROR,
                    response=f"El ejecutor para el tipo de herramienta {tool_type.value} no está registrado",
                )

            # Ejecutar herramienta
            self.logger.info(f"Ejecutando herramienta: {tool_name}, parámetros: {arguments}")
            result = await executor.execute(self.conn, tool_name, arguments)
            self.logger.debug(f"Resultado de ejecución de herramienta: {result}")
            return result

        except Exception as e:
            self.logger.error(f"Error al ejecutar herramienta {tool_name}: {e}")
            return ActionResponse(action=Action.ERROR, response=str(e))

    def get_supported_tool_names(self) -> List[str]:
        """Obtener todos los nombres de herramientas soportadas"""
        tools = self.get_all_tools()
        return list(tools.keys())

    def refresh_tools(self):
        """Refrescar caché de herramientas"""
        self._invalidate_cache()
        self.logger.debug("Caché de herramientas refrescada")

    def get_tool_statistics(self) -> Dict[str, int]:
        """Obtener estadísticas de herramientas"""
        stats = {}
        for tool_type, executor in self.executors.items():
            try:
                tools = executor.get_tools()
                stats[tool_type.value] = len(tools)
            except Exception as e:
                self.logger.error(f"Error al obtener estadísticas de herramientas {tool_type.value}: {e}")
                stats[tool_type.value] = 0
        return stats
