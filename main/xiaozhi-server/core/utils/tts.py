import os
import re
import sys
from config.logger import setup_logging
import importlib

logger = setup_logging()

punctuation_set = {
    "，",
    ",",  # Coma china + coma inglesa
    "。",
    ".",  # Punto chino + punto inglés
    "！",
    "!",  # Signo de exclamación chino + inglés
    """,
    """,
    '"',  # Comillas dobles chinas + comillas inglesas
    "：",
    ":",  # Dos puntos chinos + dos puntos ingleses
    "-",
    "－",  # Guion inglés + línea horizontal china de ancho completo
    "、",  # Coma enumerativa china
    "[",
    "]",  # Corchetes
    "【",
    "】",  # Corchetes chinos
    "~",  # Tilde
}

def create_instance(class_name, *args, **kwargs):
    # Crear instancia de TTS
    if os.path.exists(os.path.join('core', 'providers', 'tts', f'{class_name}.py')):
        lib_name = f'core.providers.tts.{class_name}'
        if lib_name not in sys.modules:
            sys.modules[lib_name] = importlib.import_module(f'{lib_name}')
        return sys.modules[lib_name].TTSProvider(*args, **kwargs)

    raise ValueError(f"Tipo de TTS no soportado: {class_name}, por favor verifica que el 'type' de la configuración esté correctamente establecido")


class MarkdownCleaner:
    """
    Encapsula la lógica de limpieza de Markdown: usa directamente MarkdownCleaner.clean_markdown(text)
    """
    # Caracteres de fórmulas
    NORMAL_FORMULA_CHARS = re.compile(r'[a-zA-Z\\^_{}\+\-\(\)\[\]=]')

    @staticmethod
    def _replace_inline_dollar(m: re.Match) -> str:
        """
        Al capturar un "$...$" completo:
          - Si contiene caracteres típicos de fórmula => eliminar los $ de ambos lados
          - De lo contrario (números puros/moneda, etc.) => mantener "$...$"
        """
        content = m.group(1)
        if MarkdownCleaner.NORMAL_FORMULA_CHARS.search(content):
            return content
        else:
            return m.group(0)

    @staticmethod
    def _replace_table_block(match: re.Match) -> str:
        """
        Función de callback cuando se encuentra un bloque de tabla completo.
        """
        block_text = match.group('table_block')
        lines = block_text.strip('\n').split('\n')

        parsed_table = []
        for line in lines:
            line_stripped = line.strip()
            if re.match(r'^\|\s*[-:]+\s*(\|\s*[-:]+\s*)+\|?$', line_stripped):
                continue
            columns = [col.strip() for col in line_stripped.split('|') if col.strip() != '']
            if columns:
                parsed_table.append(columns)

        if not parsed_table:
            return ""

        headers = parsed_table[0]
        data_rows = parsed_table[1:] if len(parsed_table) > 1 else []

        lines_for_tts = []
        if len(parsed_table) == 1:
            # Solo una fila
            only_line_str = ", ".join(parsed_table[0])
            lines_for_tts.append(f"Tabla de una sola fila: {only_line_str}")
        else:
            lines_for_tts.append(f"Los encabezados son: {', '.join(headers)}")
            for i, row in enumerate(data_rows, start=1):
                row_str_list = []
                for col_index, cell_val in enumerate(row):
                    if col_index < len(headers):
                        row_str_list.append(f"{headers[col_index]} = {cell_val}")
                    else:
                        row_str_list.append(cell_val)
                lines_for_tts.append(f"Fila {i}: {', '.join(row_str_list)}")

        return "\n".join(lines_for_tts) + "\n"

    # Precompilar todas las expresiones regulares (ordenadas por frecuencia de ejecución)
    # Los métodos estáticos replace_xxx deben definirse primero para poder referenciarlos correctamente en la lista.
    REGEXES = [
        (re.compile(r'```.*?```', re.DOTALL), ''),  # Bloques de código
        (re.compile(r'^#+\s*', re.MULTILINE), ''),  # Títulos
        (re.compile(r'(\*\*|__)(.*?)\1'), r'\2'),  # Negrita
        (re.compile(r'(\*|_)(?=\S)(.*?)(?<=\S)\1'), r'\2'),  # Cursiva
        (re.compile(r'!\[.*?\]\(.*?\)'), ''),  # Imágenes
        (re.compile(r'\[(.*?)\]\(.*?\)'), r'\1'),  # Enlaces
        (re.compile(r'^\s*>+\s*', re.MULTILINE), ''),  # Citas
        (
            re.compile(r'(?P<table_block>(?:^[^\n]*\|[^\n]*\n)+)', re.MULTILINE),
            _replace_table_block
        ),
        (re.compile(r'^\s*[*+-]\s*', re.MULTILINE), '- '),  # Listas
        (re.compile(r'\$\$.*?\$\$', re.DOTALL), ''),  # Fórmulas de bloque
        (
            re.compile(r'(?<![A-Za-z0-9])\$([^\n$]+)\$(?![A-Za-z0-9])'),
            _replace_inline_dollar
        ),
        (re.compile(r'\n{2,}'), '\n'),  # Líneas en blanco redundantes
    ]

    @staticmethod
    def clean_markdown(text: str) -> str:
        """
        Método de entrada principal: ejecuta secuencialmente todas las expresiones regulares,
        elimina o reemplaza elementos de Markdown
        """
        # Verificar si el texto es completamente en inglés y puntuación básica
        if text and all((c.isascii() or c.isspace() or c in punctuation_set) for c in text):
            # Preservar espacios originales, retornar directamente
            return text

        for regex, replacement in MarkdownCleaner.REGEXES:
            text = regex.sub(replacement, text)
        return text.strip()