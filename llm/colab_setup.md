# Running the LLM on Google Colab

Colab forgets everything between sessions. Each time: new notebook,
Runtime -> Change runtime type -> T4 GPU, then run these cells in order.

## Cell 1: install and start Ollama, download the model (3-5 min)
```python
import shutil, subprocess, time
if shutil.which("ollama") is None:
    !sudo apt-get install -y -qq zstd
    !curl -fsSL https://ollama.com/install.sh | sh
subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(5)
!ollama pull llama3.1:8b
!ollama run llama3.1:8b "Answer with one word: what colour is the sky?"
```
Should end by printing "Blue". If a later cell says "Failed to connect to Ollama", rerun this cell.

## Cell 2: get the code (needs a GitHub token with repo scope)
```python
from getpass import getpass
token = getpass("Paste GitHub token: ")
!git clone -q -b llm https://{token}@github.com/aqeelzaman/DrugLink.git
%cd /content/DrugLink
!pip install -q ollama
```
Token: github.com/settings/tokens/new, classic, tick "repo". Never paste it into a cell's text.

## Cell 3: run (change --split / --setting as needed)
```python
!PYTHONPATH=src python -m llm.run_llm --split sample --setting zeroshot
```
Use the sample first (10 s), then dev (about 10 min). Rerunning the same command resumes.
Never use --split test until the final run.

## Cell 4: download results
Files panel (folder icon) -> DrugLink -> llm -> outputs -> hover file -> ⋮ -> Download.
Then on the Mac: mv ~/Downloads/<file>.csv llm/outputs/
