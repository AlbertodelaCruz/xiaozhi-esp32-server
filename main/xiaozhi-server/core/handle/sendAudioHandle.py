import json
import time
import asyncio
from core.utils import textUtils
from core.utils.util import audio_to_data
from core.providers.tts.dto.dto import SentenceType

TAG = __name__


async def sendAudioMessage(conn, sentenceType, audios, text):
    if conn.tts.tts_audio_first_sentence:
        conn.logger.bind(tag=TAG).info(f"enviar primera voz: {text}")
        conn.tts.tts_audio_first_sentence = False
        await send_tts_message(conn, "start", None)

    if sentenceType == SentenceType.FIRST:
        await send_tts_message(conn, "sentence_start", text)

    await sendAudio(conn, audios)
    # enviar mensaje de inicio de oración
    if sentenceType is not SentenceType.MIDDLE:
        conn.logger.bind(tag=TAG).info(f"enviar mensaje de audio: {sentenceType}, {text}")

    # enviar mensaje de finalización (si es el último texto)
    if sentenceType == SentenceType.LAST:
        await send_tts_message(conn, "stop", None)
        conn.client_is_speaking = False
        if conn.close_after_chat:
            await conn.close()


def calculate_timestamp_and_sequence(conn, start_time, packet_index, frame_duration=60):
    """
    Calcula la marca de tiempo y el número de secuencia del paquete de datos de audio
    Args:
        conn: Objeto de conexión
        start_time: Tiempo de inicio (valor del contador de rendimiento)
        packet_index: Índice del paquete de datos
        frame_duration: Duración del frame (milisegundos), coincide con la codificación Opus
    Returns:
        tuple: (timestamp, sequence)
    """
    # Calcular marca de tiempo (usando la posición de reproducción)
    timestamp = int((start_time + packet_index * frame_duration / 1000) * 1000) % (
        2**32
    )

    # Calcular número de secuencia
    if hasattr(conn, "audio_flow_control"):
        sequence = conn.audio_flow_control["sequence"]
    else:
        sequence = packet_index  # Si no hay estado de control de flujo, usar índice directamente

    return timestamp, sequence


async def _send_to_mqtt_gateway(conn, opus_packet, timestamp, sequence):
    """
    Envía paquete de datos opus con cabecera de 16 bytes al mqtt_gateway
    Args:
        conn: Objeto de conexión
        opus_packet: Paquete de datos opus
        timestamp: Marca de tiempo
        sequence: Número de secuencia
    """
    # Agregar cabecera de 16 bytes al paquete de datos opus
    header = bytearray(16)
    header[0] = 1  # tipo
    header[2:4] = len(opus_packet).to_bytes(2, "big")  # longitud del payload
    header[4:8] = sequence.to_bytes(4, "big")  # secuencia
    header[8:12] = timestamp.to_bytes(4, "big")  # marca de tiempo
    header[12:16] = len(opus_packet).to_bytes(4, "big")  # longitud opus

    # enviar paquete de datos completo incluyendo cabecera
    complete_packet = bytes(header) + opus_packet
    await conn.websocket.send(complete_packet)


# Reproducir audio
async def sendAudio(conn, audios, frame_duration=60):
    """
    Envía paquete opus individual, soporta control de flujo
    Args:
        conn: Objeto de conexión
        opus_packet: Paquete de datos opus individual
        pre_buffer: Envío rápido de audio
        frame_duration: Duración del frame (milisegundos), coincide con la codificación Opus
    """
    if audios is None or len(audios) == 0:
        return

    # obtener configuración de retraso de envío
    send_delay = conn.config.get("tts_audio_send_delay", -1) / 1000.0

    if isinstance(audios, bytes):
        # Restablecer estado de control de flujo, en la primera lectura y cuando cambia la sesión
        if not hasattr(conn, "audio_flow_control") or conn.audio_flow_control.get("sentence_id") != conn.sentence_id:
            conn.audio_flow_control = {
                "last_send_time": 0,
                "packet_count": 0,
                "start_time": time.perf_counter(),
                "sequence": 0,  # Agregar número de secuencia
                "sentence_id": conn.sentence_id,
            }

        if conn.client_abort:
            return

        conn.last_activity_time = time.time() * 1000

        # Pre-buffering: los primeros 5 paquetes se envían directamente, sin retraso
        pre_buffer_count = 5
        flow_control = conn.audio_flow_control
        current_time = time.perf_counter()

        if flow_control["packet_count"] < pre_buffer_count:
            # Fase de pre-buffering, enviar directamente sin retraso
            pass
        elif send_delay > 0:
            # Usar retraso fijo
            await asyncio.sleep(send_delay)
        else:
            effective_packet = flow_control["packet_count"] - pre_buffer_count
            expected_time = flow_control["start_time"] + (
                effective_packet * frame_duration / 1000
            )
            delay = expected_time - current_time
            if delay > 0:
                await asyncio.sleep(delay)
            else:
                # Corregir error
                flow_control["start_time"] += abs(delay)

        if conn.conn_from_mqtt_gateway:
            # Calcular marca de tiempo y número de secuencia
            timestamp, sequence = calculate_timestamp_and_sequence(
                conn,
                flow_control["start_time"],
                flow_control["packet_count"],
                frame_duration,
            )
            # Llamar función común para enviar paquete de datos con cabecera
            await _send_to_mqtt_gateway(conn, audios, timestamp, sequence)
        else:
            # Enviar paquete de datos opus directamente, sin agregar cabecera
            await conn.websocket.send(audios)
        conn.client_is_speaking = True

        # Actualizar estado de control de flujo
        flow_control["packet_count"] += 1
        flow_control["sequence"] += 1
        flow_control["last_send_time"] = time.perf_counter()
    else:
        # Audio tipo archivo usa reproducción normal
        start_time = time.perf_counter()
        play_position = 0

        # Ejecutar pre-buffering
        pre_buffer_frames = min(5, len(audios))
        for i in range(pre_buffer_frames):
            if conn.conn_from_mqtt_gateway:
                # Calcular marca de tiempo y número de secuencia
                timestamp, sequence = calculate_timestamp_and_sequence(
                    conn, start_time, i, frame_duration
                )
                # Llamar función común para enviar paquete de datos con cabecera
                await _send_to_mqtt_gateway(conn, audios[i], timestamp, sequence)
            else:
                # Enviar paquete de pre-buffering directamente, sin agregar cabecera
                await conn.websocket.send(audios[i])
            conn.client_is_speaking = True
        remaining_audios = audios[pre_buffer_frames:]

        # Reproducir frames de audio restantes
        for i, opus_packet in enumerate(remaining_audios):
            if conn.client_abort:
                break

            # Restablecer estado sin sonido
            conn.last_activity_time = time.time() * 1000

            if send_delay > 0:
                # Modo de retraso fijo
                await asyncio.sleep(send_delay)
            else:
                 # Calcular tiempo de envío esperado
                expected_time = start_time + (play_position / 1000)
                current_time = time.perf_counter()
                delay = expected_time - current_time
                if delay > 0:
                    await asyncio.sleep(delay)

            if conn.conn_from_mqtt_gateway:
                # Calcular marca de tiempo y número de secuencia (usar índice actual del paquete de datos para asegurar continuidad)
                packet_index = pre_buffer_frames + i
                timestamp, sequence = calculate_timestamp_and_sequence(
                    conn, start_time, packet_index, frame_duration
                )
                # Llamar función común para enviar paquete de datos con cabecera
                await _send_to_mqtt_gateway(conn, opus_packet, timestamp, sequence)
            else:
                # Enviar paquete de datos opus directamente, sin agregar cabecera
                await conn.websocket.send(opus_packet)

            conn.client_is_speaking = True

            play_position += frame_duration


async def send_tts_message(conn, state, text=None):
    """Enviar mensaje de estado TTS"""
    if text is None and state == "sentence_start":
        return
    message = {"type": "tts", "state": state, "session_id": conn.session_id}
    if text is not None:
        message["text"] = textUtils.check_emoji(text)

    # Finalizar reproducción TTS
    if state == "stop":
        # Reproducir tono de notificación
        tts_notify = conn.config.get("enable_stop_tts_notify", False)
        if tts_notify:
            stop_tts_notify_voice = conn.config.get(
                "stop_tts_notify_voice", "config/assets/tts_notify.mp3"
            )
            audios = audio_to_data(stop_tts_notify_voice, is_opus=True)
            await sendAudio(conn, audios)
        # Limpiar estado de habla del servidor
        conn.clearSpeakStatus()

    # Enviar mensaje al cliente
    await conn.websocket.send(json.dumps(message))


async def send_stt_message(conn, text):
    """Enviar mensaje de estado STT"""
    end_prompt_str = conn.config.get("end_prompt", {}).get("prompt")
    if end_prompt_str and end_prompt_str == text:
        await send_tts_message(conn, "start")
        return

    # Analizar formato JSON, extraer el contenido real del habla del usuario
    display_text = text
    try:
        # Intentar analizar formato JSON
        if text.strip().startswith("{") and text.strip().endswith("}"):
            parsed_data = json.loads(text)
            if isinstance(parsed_data, dict) and "content" in parsed_data:
                # Si es formato JSON con información del hablante, mostrar solo la parte content
                display_text = parsed_data["content"]
                # Guardar información del hablante en el objeto conn
                if "speaker" in parsed_data:
                    conn.current_speaker = parsed_data["speaker"]
    except (json.JSONDecodeError, TypeError):
        # Si no es formato JSON, usar texto original directamente
        display_text = text
    stt_text = textUtils.get_string_no_punctuation_or_emoji(display_text)
    await conn.websocket.send(
        json.dumps({"type": "stt", "text": stt_text, "session_id": conn.session_id})
    )
    await send_tts_message(conn, "start")
