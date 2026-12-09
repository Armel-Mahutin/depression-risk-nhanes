# Guide de déploiement

Deux mises en ligne, toutes les deux gratuites :

1. **L'API** (FastAPI) sur **Hugging Face Spaces**, dans un conteneur Docker.
2. **L'appli web** (Streamlit) sur **Streamlit Community Cloud**, branchée sur ton dépôt GitHub. Elle appelle l'API.

Compte environ 20 minutes la première fois.

## Étape 1 · Mettre le projet sur GitHub

1. Sur github.com, crée un nouveau dépôt public, par exemple `depression-risk-nhanes`.
2. Clique sur « uploading an existing file » et glisse tout le contenu du dossier dézippé (dossiers et fichiers), sauf le dossier `data`, trop lourd et inutile en ligne.
3. Clique sur « Commit changes ».

Astuce : si le glisser-déposer ignore le dossier `.streamlit` (dossier caché), ce n'est pas grave. Il ne sert qu'aux couleurs de l'appli.

## Étape 2 · Déployer l'API sur Hugging Face

1. Crée un compte sur huggingface.co.
2. Va sur « New Space ». Nom : `depression-risk-api`. SDK : **Docker**, modèle « Blank ». Visibilité : Public.
3. Dans l'onglet « Files », clique sur « Add file », puis « Upload files ». Dépose uniquement le fichier `hf/Dockerfile` du projet. Ce Dockerfile récupère tout seul le code depuis ton dépôt GitHub.
4. Valide. Hugging Face construit l'image en 3 à 5 minutes. Quand le statut passe à « Running », ouvre :
   `https://<ton-pseudo>-depression-risk-api.hf.space/docs`
   C'est la documentation interactive de ton API, où l'on peut tester `/predict`.

Hugging Face met l'API en veille après un temps d'inactivité. Le premier appel peut alors prendre quelques dizaines de secondes.

## Étape 3 · Déployer l'appli sur Streamlit Community Cloud

1. Va sur share.streamlit.io et connecte-toi avec ton compte GitHub.
2. Clique sur « Create app », puis « Deploy a public app from GitHub ».
3. Choisis le dépôt `depression-risk-nhanes`, la branche `main` et le fichier `app.py`.
4. Dans « Advanced settings », choisis Python 3.13. Dans « Secrets », colle :
   ```
   API_URL = "https://<ton-pseudo>-depression-risk-api.hf.space"
   ```
5. Clique sur « Deploy ». Au bout de quelques minutes, tu as un lien du type `https://depression-risk.streamlit.app`.

Sans `API_URL`, l'appli fonctionne quand même : elle utilise le modèle inclus dans le dépôt. Le résultat indique la source utilisée (« Source : API » ou « Source : modèle local »).

## Étape 4 · Mettre les liens partout

- Dans `README.md`, remplace les deux liens d'exemple en haut par tes vrais liens.
- Ajoute le projet à ton portfolio, à ton CV (rubrique Projets data) et à LinkedIn (rubrique Projets).

## Mettre à jour le modèle plus tard

Modifie le code, relance `python train.py` sur ton ordinateur, puis dépose à nouveau le dossier `model` sur GitHub. Streamlit redéploie tout seul ; sur Hugging Face, clique sur « Restart » (« Factory rebuild ») pour récupérer la nouvelle version.
