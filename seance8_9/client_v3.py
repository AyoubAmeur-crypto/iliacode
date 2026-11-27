"""V3 chat formatting shared by supervised training and vLLM inference."""
import json
import os
import urllib.request

from client import ADRESSE, FIN

CODE = "Réponds uniquement par un bloc Markdown délimité par ```python et ```, sans texte autour."
RULES = {
    "fonction": CODE + " Écris la fonction demandée.",
    "tests": CODE + " Écris des fonctions test_ avec des assertions, y compris pour les cas limites.",
    "explication": "Explique en français, en 300 caractères maximum, sans bloc de code.",
}


def messages(text, task):
    return [{"role": "system", "content": RULES[task]}, {"role": "user", "content": text}]


def demander(texte, type_demande, modele="moteur", n_max=400):
    body = {
        "model": modele, "messages": messages(texte, type_demande),
        "max_tokens": n_max, "temperature": 0.0, "top_p": 1.0,
        "seed": 0, "stop_token_ids": [FIN],
    }
    request = urllib.request.Request(
        ADRESSE + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + os.environ["CLE_ILIACODE"]},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        choice = json.load(response)["choices"][0]
    return choice["message"]["content"] or "", choice["finish_reason"] == "stop"
