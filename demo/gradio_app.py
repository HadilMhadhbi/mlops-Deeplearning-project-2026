"""Interface de démonstration Gradio, connectée à l'API DeepFake Shield.

L'interface n'embarque pas de modèle : elle envoie l'image à ``POST /predict``
et affiche la réponse, comme le ferait une application cliente.

Lancement (l'API doit tourner) :
    python -m demo.gradio_app            # http://127.0.0.1:7860
    API_URL=http://127.0.0.1:8001 python -m demo.gradio_app
"""

from __future__ import annotations

import io
import os

import gradio as gr
import httpx
from PIL import Image

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")


def analyze(
    image: Image.Image | None, api_url: str = API_URL, client: httpx.Client | None = None
) -> tuple[dict[str, float], str]:
    """Envoie l'image à l'API et met en forme la réponse.

    Args:
        image: Image choisie dans l'interface.
        api_url: Adresse de l'API.
        client: Client HTTP (injecté dans les tests).

    Returns:
        Les probabilités par classe (composant ``gr.Label``) et un texte de décision.
    """
    if image is None:
        return {}, "Choisissez une image de visage."
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=95)
    http = client or httpx.Client(timeout=30)
    try:
        response = http.post(
            f"{api_url}/predict",
            files={"file": ("image.jpg", buffer.getvalue(), "image/jpeg")},
        )
    except httpx.HTTPError as error:
        return {}, f"❌ API injoignable ({api_url}) : {error}"
    if response.status_code != 200:
        detail = response.json().get("detail", response.text)
        return {}, f"❌ Erreur {response.status_code} : {detail}"

    body = response.json()
    probability = body["probability_fake"]
    verdict = (
        "🚫 **Deepfake détecté : image bloquée.**"
        if body["is_fake"]
        else "✅ **Visage jugé authentique : image autorisée.**"
    )
    details = (
        f"{verdict}\n\nProbabilité d'être fake : **{probability:.1%}** "
        f"(seuil {body['threshold']:.0%}) — modèle `{body['model_name']}`"
    )
    return {"Fake": probability, "Réelle": 1 - probability}, details


def build_interface(api_url: str = API_URL) -> gr.Blocks:
    """Construit l'interface Gradio."""
    with gr.Blocks(title="DeepFake Shield AI") as interface:
        gr.Markdown(
            "# 🛡️ DeepFake Shield AI\n"
            "Déposez une photo de visage : l'API indique s'il s'agit d'un deepfake."
        )
        with gr.Row():
            image = gr.Image(type="pil", label="Visage à analyser")
            with gr.Column():
                label = gr.Label(num_top_classes=2, label="Résultat")
                decision = gr.Markdown()
        gr.Button("Analyser", variant="primary").click(
            lambda img: analyze(img, api_url), inputs=image, outputs=[label, decision]
        )
    return interface


if __name__ == "__main__":
    build_interface().launch(server_name="127.0.0.1", server_port=7860)
