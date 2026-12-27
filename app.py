
import os
import streamlit as st

from dotenv import load_dotenv
from huggingface_hub import InferenceClient

# ==========================================
# 1. CONFIGURACIÓN
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="Noe",
    page_icon="🌍",
    layout="centered"
)

SYSTEM_PROMPT = """
Eres EuropaChat, un asistente europeo de inteligencia artificial.

Tu personalidad:
- Hablas español de forma natural.
- Eres educado, claro y profesional.
- Das respuestas útiles y estructuradas.
- Reconoces cuando no conoces una respuesta.
- No inventas datos.
- Respetas la privacidad del usuario.

Tu objetivo es ayudar a las personas.
"""

# ==========================================
# 2. RECUPERAR LAS CREDENCIALES
# ==========================================

def get_secret(name, default=""):

    # Primero intentamos obtener el secreto
    # de Streamlit Community Cloud.

    try:
        value = st.secrets.get(name)

        if value:
            return str(value)

    except Exception:
        pass

    # Si estamos ejecutando la aplicación
    # localmente, utilizamos el archivo .env.

    return os.getenv(name, default)


HF_TOKEN = get_secret("HF_TOKEN")

HF_MODEL_ID = get_secret("HF_MODEL_ID")


# ==========================================
# 3. CREAR CLIENTE DE HUGGING FACE
# ==========================================

def create_client():

    if not HF_TOKEN:
        raise ValueError(
            "No se ha configurado el token HF_TOKEN."
        )

    if not HF_MODEL_ID:
        raise ValueError(
            "No se ha configurado HF_MODEL_ID."
        )

    client = InferenceClient(
        token=HF_TOKEN,
        timeout=120
    )

    return client


# ==========================================
# 4. GENERAR RESPUESTA EN STREAMING
# ==========================================

def generate_response(messages):
    """
    Genera una respuesta progresivamente.

    InferenceClient devuelve fragmentos de texto
    conforme el modelo genera nuevos tokens.
    """

    client = create_client()

    stream = client.chat_completion(
        model=HF_MODEL_ID,
        messages=messages,
        max_tokens=600,
        temperature=0.5,
        stream=True
    )

    for event in stream:

        # Recuperamos el texto del fragmento.

        delta = event.choices[0].delta

        content = getattr(
            delta,
            "content",
            None
        )

        if isinstance(content, str) and content:
            yield content


# ==========================================
# 5. INICIALIZAR HISTORIAL
# ==========================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# ==========================================
# 6. BARRA LATERAL
# ==========================================

with st.sidebar:

    st.title("🌍 Noe")

    st.caption("Asistente de inteligencia artificial")

    st.divider()

    st.write("Configuración")

    st.caption(
        "Modelo: " + (
            HF_MODEL_ID
            if HF_MODEL_ID
            else "Sin configurar"
        )
    )

    if st.button(
        "🗑️ Nueva conversación",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()

    st.divider()

    st.caption(
        "Prototipo experimental. "
        "No introduzcas datos personales "
        "ni información confidencial."
    )


# ==========================================
# 7. INTERFAZ PRINCIPAL
# ==========================================

st.title("Hola, soy Noe 👋")

st.markdown(
    """
    Tu asistente experimental con modelos
    de inteligencia artificial europeos.
    """
)

st.divider()


# ==========================================
# 8. MOSTRAR CONVERSACIÓN
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ==========================================
# 9. RECIBIR MENSAJE
# ==========================================

prompt = st.chat_input(
    "¿En qué puedo ayudarte?"
)

if prompt:

    # Guardamos el mensaje del usuario.

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    # Lo mostramos en pantalla.

    with st.chat_message("user"):

        st.markdown(prompt)

    # Preparamos el historial del modelo.

    history = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    # Limitamos los últimos mensajes
    # para controlar el tamaño del contexto.

    history.extend(
        st.session_state.messages[-12:]
    )

    # ======================================
    # 10. RESPUESTA DE LA IA
    # ======================================

    with st.chat_message("assistant"):

        try:

            # st.write_stream muestra los fragmentos
            # progresivamente en la interfaz.

            answer = st.write_stream(
                generate_response(history)
            )

            # Guardamos la respuesta completa.

            if answer:

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            else:

                st.warning(
                    "El modelo no ha generado contenido."
                )

        except Exception as error:

            error_message = str(error)

            if (
                "402" in error_message
                or "credit" in error_message.lower()
                or "payment" in error_message.lower()
            ):

                st.error(
                    "Hugging Face no dispone de créditos "
                    "gratuitos de inferencia para esta cuenta."
                )

            elif (
                "503" in error_message
                or "provider" in error_message.lower()
            ):

                st.error(
                    "El modelo o proveedor de inferencia "
                    "no está disponible actualmente."
                )

            else:

                st.error(
                    "No se ha podido generar la respuesta."
                )

            # Información técnica para depuración.

            st.caption(
                f"Error técnico: {type(error).__name__}"
            )
