import os
import json
import time
from typing import Optional, Tuple, List
from .base import ASRProviderBase
from config.logger import setup_logging
from core.providers.asr.dto.dto import InterfaceType
import vosk

TAG = __name__
logger = setup_logging()

class ASRProvider(ASRProviderBase):
    def __init__(self, config: dict, delete_audio_file: bool = True):
        super().__init__()
        self.interface_type = InterfaceType.LOCAL
        self.model_path = config.get("model_path")
        self.output_dir = config.get("output_dir", "tmp/")
        self.delete_audio_file = delete_audio_file
        
        # inicializaciónVOSKmodelo
        self.model = None
        self.recognizer = None
        self._load_model()
        
        # 确保输出目录存在
        os.makedirs(self.output_dir, exist_ok=True)

    def _load_model(self):
        """cargarVOSKmodelo"""
        try:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"VOSK模型路径不存在: {self.model_path}")
                
            logger.bind(tag=TAG).info(f"ejecutandocargarVOSKmodelo: {self.model_path}")
            self.model = vosk.Model(self.model_path)

            # inicializaciónVOSKreconocimiento器（采样率必须为16kHz）
            self.recognizer = vosk.KaldiRecognizer(self.model, 16000)

            logger.bind(tag=TAG).info("VOSKmodeloCargado exitosamente")
        except Exception as e:
            logger.bind(tag=TAG).error(f"cargarVOSKmodelofalló: {e}")
            raise

    async def speech_to_text(
        self, audio_data: List[bytes], session_id: str, audio_format: str = "opus"
    ) -> Tuple[Optional[str], Optional[str]]:
        """将vozdatos转换为文本"""
        file_path = None
        try:
            # verificarmodelo是否Cargado exitosamente
            if not self.model:
                logger.bind(tag=TAG).error("VOSKmodelo未cargar，无法进行reconocimiento")
                return "", None

            # 解码audio（如果原始格式是Opus）
            if audio_format == "pcm":
                pcm_data = audio_data
            else:
                pcm_data = self.decode_opus(audio_data)
                
            if not pcm_data:
                logger.bind(tag=TAG).warning("解码后的PCMdatos为空，无法进行reconocimiento")
                return "", None
                
            # 合并PCMdatos
            combined_pcm_data = b"".join(pcm_data)
            if len(combined_pcm_data) == 0:
                logger.bind(tag=TAG).warning("合并后的PCMdatos为空")
                return "", None

            # 判断是否guardar为WAVarchivo
            if not self.delete_audio_file:
                file_path = self.save_audio_to_file(pcm_data, session_id)

            start_time = time.time()
            
            
            # 进行reconocimiento（VOSK推荐每次送入2000字节的datos）
            chunk_size = 2000
            text_result = ""
            
            for i in range(0, len(combined_pcm_data), chunk_size):
                chunk = combined_pcm_data[i:i+chunk_size]
                if self.recognizer.AcceptWaveform(chunk):
                    result = json.loads(self.recognizer.Result())
                    text = result.get('text', '')
                    if text:
                        text_result += text + " "
            
            # obtener最终resultado
            final_result = json.loads(self.recognizer.FinalResult())
            final_text = final_result.get('text', '')
            if final_text:
                text_result += final_text
            
            logger.bind(tag=TAG).debug(
                f"VOSK语音识别耗时: {time.time() - start_time:.3f}s | 结果: {text_result.strip()}"
            )
            
            return text_result.strip(), file_path
            
        except Exception as e:
            logger.bind(tag=TAG).error(f"VOSKReconocimiento de voz falló: {e}")
            return "", None
        finally:
            # archivo清理逻辑
            if self.delete_audio_file and file_path and os.path.exists(file_path):
                try:
                    os.remove(file_path)
                    logger.bind(tag=TAG).debug(f"Archivo de audio temporal eliminado: {file_path}")
                except Exception as e:
                    logger.bind(tag=TAG).error(f"Error al eliminar archivo: {file_path} | error: {e}")
