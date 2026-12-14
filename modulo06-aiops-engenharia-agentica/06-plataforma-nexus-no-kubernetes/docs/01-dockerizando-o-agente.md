# Dockerizando o agente — o artefato de IA imutável

> Este doc cobre o [`Dockerfile`](../Dockerfile) e o [`.dockerignore`](../.dockerignore). É o primeiro passo para tirar o Nexus do `venv` local.
>
> **Em 30 segundos**
>
> - Uma **imagem Docker** congela tudo de que o agente precisa: Python, bibliotecas e código. O que roda no seu notebook roda igual no cluster.
> - Base `python:3.12-slim`: versão fixa (adeus problemas com o 3.14) e menor superfície de ataque.
> - **Ordem das camadas** importa: copiar o `requirements.txt` e instalar **antes** do código deixa os rebuilds rápidos.
> - O `.dockerignore` impede que `.env` e `venv` vazem para dentro da imagem.
> - Ele também exclui `data/*.json`, o que quebra os labs 07 e 09 dentro do container.

---

## O que é

**Analogia: a marmita congelada.** Cozinhar na casa de cada amigo é uma loteria: o fogão é diferente, falta um tempero. A marmita congelada sai pronta da sua cozinha e só precisa ser aquecida. A imagem é a marmita; o `docker run` é o micro-ondas.

```text
Dockerfile ──docker build──► imagem nexus-bot:v1 (imutável) ──docker run──► container
                                                             └──► Kubernetes (doc 02)
```

| `venv` local | Imagem Docker |
| --- | --- |
| Depende do Python instalado na máquina | Python fixo dentro da imagem |
| Cada pessoa instala e configura | `docker run` e pronto |
| "Na minha máquina funciona" | Funciona igual em qualquer lugar com Docker |
| A chave fica no `.env` do projeto | A chave entra em tempo de execução (`-e` ou Secret) |

> ✅ **Checkpoint**: a imagem é o **artefato** do agente: versionado (`v1`), imutável e o mesmo em todo lugar.

---

## Como está no projeto

```dockerfile
# Dockerfile
# Imagem base estável validada para nossas bibliotecas de IA
FROM python:3.12-slim

# Instalação de dependências para compilação (necessário para o tiktoken/PyO3)
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Instalação das dependências Python primeiro para aproveitar o cache do Docker
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia o restante do código do projeto
COPY . .

# Variáveis de ambiente críticas
# 1. Impede travamentos de fork no macOS/Docker
ENV OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
# 2. Garante que o Python enxergue a pasta 'core'
ENV PYTHONPATH=/app

# Comando que dispara o Nexus-Bot (Projeto Final)
CMD ["python", "labs/lab12_projeto_final.py"]
```

| Linha | Por quê |
| --- | --- |
| `FROM python:3.12-slim` | Versão fixa e compatível com CrewAI/Pydantic; `slim` tem menos pacotes, ou seja, menos CVEs |
| `build-essential` | Algumas dependências compilam código nativo na instalação |
| `rm -rf /var/lib/apt/lists/*` | Apaga o cache do apt na **mesma** camada: imagem menor |
| `COPY requirements.txt` → `pip install` → `COPY . .` | Mudou só código? O Docker reaproveita a camada do `pip install` (minutos economizados) |
| `--no-cache-dir` | Não guarda o cache do pip dentro da imagem |
| `ENV PYTHONPATH=/app` | `import core` funciona de qualquer pasta, sem depender do truque de `sys.path` dos labs |
| `CMD [...]` | O que roda por padrão: o projeto final (orquestração hierárquica) |

### O que fica de fora

```text
# .dockerignore
venv/
.env
__pycache__/
*.pyc
.git/
data/*.json
```

| Entrada | Por quê |
| --- | --- |
| `.env` | **Segredo** nunca entra na imagem: quem baixar a imagem levaria a sua chave |
| `venv/` | Ambiente do seu SO; dentro da imagem o `pip install` já resolveu |
| `.git/`, `__pycache__/` | Peso inútil |
| `data/*.json` | Mantém dados fora da imagem (veja as pegadinhas) |

### Ciclo de vida local

```bash
docker build -t nexus-bot:v1 .
docker run --rm -e GROQ_API_KEY="gsk_..." nexus-bot:v1
```

A chave entra pela flag `-e` em **tempo de execução**. A mesma imagem serve para chaves diferentes.

---

## ⚠️ Pegadinhas

- **Labs 07 e 09 quebram no container.** Eles leem `data/trivy.json` e `data/inventario_cloud.json`, que o `.dockerignore` excluiu. Rodar `docker run ... python labs/lab07_devsecops.py` termina em `FileNotFoundError`. O projeto final (o `CMD`) não depende desses arquivos, por isso o problema passa despercebido.
- **`latest` × `v1`.** A tag `v1` é explícita. Se você reconstruir com a mesma tag, o conteúdo muda e o nome não. Suba a versão (`v2`) a cada mudança relevante.
- **`COPY . .` copia o que o `.dockerignore` não barrar.** Um `secrets.txt` novo na raiz vai para a imagem. Revise o `.dockerignore` quando aparecer arquivo sensível.
- **Roda como root.** A imagem não cria usuário; o processo roda como `root` dentro do container. Para um agente que executa ferramentas, isso aumenta o estrago de um comando errado.

---

## 🧪 Exercício

1. Adicione um usuário sem privilégios (`RUN useradd -m nexus` e `USER nexus`) e confirme que os labs ainda rodam.
2. Compare o tamanho da imagem com e sem `build-essential` (`docker images`). Pesquise um *multi-stage build* que compila numa etapa e copia só o resultado para a imagem final.
3. Decida o que fazer com `data/*.json`: tirar da `.dockerignore`, montar como volume ou levar para o S3 do LocalStack (doc 03).

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Receita da imagem | [`Dockerfile`](../Dockerfile) | Ordem das camadas, `PYTHONPATH`, `CMD` |
| O que não entra | [`.dockerignore`](../.dockerignore) | `.env` e `data/*.json` |
| O que entra no `pip install` | [`requirements.txt`](../requirements.txt) | Versões fixadas |
| Comando padrão | [`labs/lab12_projeto_final.py`](../labs/lab12_projeto_final.py) | O projeto final |

---

⬅️ Anterior: [00 · Por onde começar](./00-START-HERE.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [02 · Kubernetes local com Minikube](./02-kubernetes-local-com-minikube.md)**
