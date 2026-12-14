# CI/CD Copilot — o agente como revisor de pipeline

> Este doc cobre o [`lab08`](../labs/lab08_cicd.py) e os arquivos [`workflow_lento.yaml`](../data/workflow_lento.yaml) e [`workflow_rapido.yaml`](../data/workflow_rapido.yaml). Antes, leia o padrão "tool que lê arquivo" no [00 · Por onde começar](./00-START-HERE.md#o-padrão-dos-três-labs-tool-que-lê-llm-que-interpreta).
>
> **Em 30 segundos**
>
> - Pipeline lento custa **tempo de feedback** do dev e **dinheiro** de runner.
> - O desperdício mais comum: baixar todas as dependências do zero a cada execução. A solução é **cache**.
> - O agente lê o workflow do GitHub Actions, aponta o gargalo e reescreve o trecho.
> - Dois conceitos ficam como desenho: **CI adaptativo** (rodar só o que a mudança afeta) e **gate pós-deploy com auto-rollback**.
> - O "ganho estimado" que o agente promete é um palpite; só o histórico de execuções diz o ganho real.

---

## O que é

**Analogia: a feira toda manhã.** Imagine cozinhar todo dia indo à feira comprar **todos** os ingredientes, inclusive sal e óleo, que você já tinha ontem. Cache é a despensa: você só compra o que acabou ou mudou. A "lista de compras" que define se algo mudou é o `package-lock.json`.

```text
sem cache:  push ─► checkout ─► npm install (baixa tudo, minutos) ─► build ─► test
com cache:  push ─► checkout ─► restaura ~/.npm (segundos) ─► npm install (quase nada a baixar) ─► build ─► test
                                   ▲
                    chave = SO + hash(package-lock.json): mudou o lock, invalida o cache
```

| Ideia da aula | O que é | No lab |
| --- | --- | --- |
| **Otimização de build e cache** | Reaproveitar dependências e camadas entre execuções | ✅ é o foco do lab |
| **CI adaptativo** | Olhar os arquivos alterados e rodar só os jobs afetados | 🧪 conceito |
| **Gate de qualidade e auto-rollback** | Após o deploy, vigiar os 5xx por alguns minutos e reverter sozinho se subir | 🧪 conceito (parente do [canary do projeto 02](../../02-kubernetes-gitops-e-troubleshooting/docs/02-canary-go-no-go.md)) |

> ✅ **Checkpoint**: o pipeline mais rápido é o que não refaz trabalho. Cache para o que não mudou, e rodar só o que foi afetado.

---

## Como está no projeto

### O pipeline lento

```yaml
# data/workflow_lento.yaml
name: CI Checkout Service
on: [push]
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Install Dependencies
        run: npm install  # ERRO: Sem cache, baixa tudo toda vez
      - name: Build
        run: npm run build
      - name: Run Tests
        run: npm test
```

### O lab

```python
# labs/lab08_cicd.py
@tool("analyze_workflow_yaml")
def analyze_workflow_yaml(file_path: str) -> str:
    """Reads a CI/CD workflow YAML file and returns its content for bottleneck analysis."""
    with open(file_path, 'r', encoding='utf-8') as file:
        return file.read()

yaml_workflow_path = os.path.join(PROJECT_ROOT, "data", "workflow_lento.yaml")

agent = get_cicd_agent(tools=[analyze_workflow_yaml])

task_optimize_cicd = Task(
    description=f"""
    Analise o workflow em '{yaml_workflow_path}'. 
    Identifique por que ele está lento e custando caro (dica: falta de cache). 
    Reescreva o trecho do YAML aplicando as melhores práticas de cache para Node.js 
    e explique quanto tempo estimamos economizar.""",
    agent=agent,
    expected_output="Sugestão de YAML otimizado com explicação técnica das melhorias."
)
```

O agente devolve texto (YAML sugerido + explicação); nada é gravado nem commitado. É o papel de **revisor**, não de executor.

### A referência

```yaml
# data/workflow_rapido.yaml
      - name: Cache e Instala Dependências
        uses: actions/cache@v3
        id: cache
        with:
          path: ~/.npm
          key: ${{ runner.os }}-node-${{ hashFiles('package-lock.json') }}
          restore-keys: |
            ${{ runner.os }}-node-

      - name: Instala Dependências
        run: npm install
```

| Peça | Papel |
| --- | --- |
| `path: ~/.npm` | Guarda o cache de pacotes do npm (não o `node_modules`) |
| `key: ...hashFiles('package-lock.json')` | Cache exato: mesmo lock, mesmo cache |
| `restore-keys` | Se não houver cache exato, usa o mais recente do mesmo SO e baixa só a diferença |

---

## ⚠️ Pegadinhas

- **A referência ainda tem espaço para melhorar.** Para CI, `npm ci` é o comando indicado (instala exatamente o que está no lock e falha se ele estiver dessincronizado). E `actions/setup-node` com `cache: 'npm'` faz esse mesmo cache em uma linha. Use o arquivo como ilustração do conceito, não como modelo final.
- **"Economiza 60%" é palpite.** A tarefa pede "quanto tempo estimamos economizar", e o LLM vai inventar um número convincente. O ganho real sai do histórico de execuções (antes × depois).
- **Cache errado é pior que nenhum.** Chave sem o hash do lock serve dependência velha e gera build "verde" com versão errada.
- **YAML sugerido sem validação.** Indentação errada num workflow quebra o pipeline inteiro. Valide (ex.: com `actionlint`) antes do merge.

---

## 🧪 Exercício

1. **CI adaptativo.** Adicione ao workflow um filtro de caminhos: o job de testes do front só roda se algo em `frontend/**` mudou (`on.push.paths` ou uma action de detecção de mudanças). Peça ao agente para propor o mesmo a partir de um `git diff --name-only`.
2. **Gate com auto-rollback.** Desenhe um job pós-deploy que consulta a taxa de 5xx (a consulta PromQL do [projeto 03](../../03-aiops-preditivo-e-chatops/docs/01-nl2promql-e-alerta-preditivo.md#linguagem-natural--promql)) a cada minuto por 5 minutos e, se passar do limite, roda o rollback. Quem decide é o **código**; o LLM só escreve o resumo do que aconteceu.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Pipeline sem cache | [`data/workflow_lento.yaml`](../data/workflow_lento.yaml) | `npm install` a seco |
| Pipeline com cache | [`data/workflow_rapido.yaml`](../data/workflow_rapido.yaml) | `actions/cache`, `key`, `restore-keys` |
| Tool e tarefa | [`labs/lab08_cicd.py`](../labs/lab08_cicd.py) | `analyze_workflow_yaml`, "dica: falta de cache" |
| Persona | [`core/agents.py`](../core/agents.py) | `get_cicd_agent` |

---

⬅️ Anterior: [01 · Triagem de vulnerabilidades com IA](./01-triagem-de-vulnerabilidades-com-ia.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [03 · FinOps com IA](./03-finops-com-ia.md)**
