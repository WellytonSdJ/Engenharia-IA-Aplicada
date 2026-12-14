# RAG de runbooks e post-mortem — a documentação que trabalha no plantão

> Este doc cobre o [`lab10`](../labs/lab10_remediation.py) e o arquivo [`data/runbook_db.md`](../data/runbook_db.md). RAG como "consulte antes de gerar" foi apresentado no [projeto 01](../../01-fundamentos-e-iac-copilot/docs/02-rag-e-prompting-para-infra.md); aqui a consulta lê um documento de verdade.
>
> **Em 30 segundos**
>
> - **Playbook vivo**: o runbook deixa de ser um PDF esquecido e vira uma ferramenta que o agente consulta no meio do incidente.
> - No Nexus, a recuperação é **por chave**: `consult_runbook("db")` abre `data/runbook_db.md`. Simples e previsível.
> - Um RAG de runbooks de verdade busca por **significado** (embeddings), porque o alerta não vem com o nome do arquivo.
> - **Post-mortem automático**: a IA monta a linha do tempo e o rascunho a partir do que aconteceu.
> - O runbook do lab termina **antes** do comando de correção. O que o agente apresentar como "comando exato" veio da memória dele, não do documento.

---

## O que é

**Analogia: o copiloto com o manual de emergência.** Quando acende uma luz no painel do avião, o copiloto não improvisa: abre o checklist daquela pane e lê passo a passo. O runbook é o checklist; o agente é o copiloto que sabe **qual página** abrir e a lê em voz alta.

```text
alerta: "Saturação de Conexões" no db
   │
   ▼
consult_runbook("db") ─► data/runbook_db.md ─► sintoma · diagnóstico · (remediação)
   │
   ▼
LLM: plano de remediação + rascunho de post-mortem
```

| Recuperação | Como acha o documento | Quando serve |
| --- | --- | --- |
| **Por chave** (este lab) | Nome do serviço → nome do arquivo | Poucos runbooks, um por serviço |
| **Semântica** (embeddings) | Texto do alerta → runbooks mais parecidos | Muitos documentos, alertas em texto livre |
| **Híbrida** | Filtro por serviço + busca semântica dentro dele | O melhor dos dois |

A busca semântica foi construída do zero no [módulo 04](../../../modulo04-criacao-agentes-autonomos/03-memoria-e-reflexao-em-agentes-autonomos/docs/01-embeddings-e-similaridade.md).

> ✅ **Checkpoint**: RAG não é sobre o algoritmo de busca. É sobre a resposta vir **do documento da empresa**, e não do que o modelo acha.

---

## Como está no projeto

### A tool

```python
# labs/lab10_remediation.py
@tool("consult_runbook")
def consult_runbook(service_name: str) -> str:
    """Reads the official runbook file for a specific service and returns the remediation steps."""
    runbook_path = os.path.join(PROJECT_ROOT, "data", f"runbook_{service_name}.md")
    try:
        with open(runbook_path, 'r', encoding='utf-8') as file:
            return file.read()
    except FileNotFoundError:
        return f"Error: Runbook for service '{service_name}' not found."
```

| Linha-chave | Por quê |
| --- | --- |
| `f"runbook_{service_name}.md"` | Convenção de nome: um runbook por serviço |
| `except FileNotFoundError` | Serviço sem runbook vira mensagem para o agente, não exceção |
| `return file.read()` | O documento inteiro entra no contexto. Funciona porque ele é curto |

### A tarefa

```python
# labs/lab10_remediation.py
task_remediate_incident = Task(
    description="""
    Recebemos um alerta de 'Saturação de Conexões' no banco de dados (db). 
    1. Consulte o runbook oficial para o serviço 'db'.
    2. Identifique o comando SQL exato para limpar conexões ociosas.
    3. Escreva um rascunho de 'Post-mortem' resumindo o incidente e a solução aplicada.""",
    agent=agent,
    expected_output="Plano de remediação baseado no runbook e rascunho de Post-mortem."
)
```

### O runbook

```markdown
<!-- data/runbook_db.md (completo) -->
# Runbook: Saturação de Conexões no PostgreSQL

## 🚨 Sintoma
- Alerta: `PostgresqlTooManyConnections`
- Erro na aplicação: "FATAL: remaining connection slots are reserved for non-replication superuser connections"
- Latência de escrita > 500ms.

## 🔍 Diagnóstico (Troubleshooting)
O Engenheiro de SRE deve verificar a contagem de processos ativos e seu estado:
SELECT count(*), state FROM pg_stat_activity GROUP BY state;
```

O arquivo termina aí, com um bloco de código aberto e sem nenhuma seção de remediação. O passo 2 da tarefa pede "o comando SQL exato para limpar conexões ociosas", e esse comando **não está no documento**.

---

## Post-mortem automático

O post-mortem é o documento depois do incidente: o que aconteceu, quando, impacto, causa raiz, o que foi feito e o que muda para não repetir. O pior dele é reconstruir a linha do tempo de madrugada. A IA ajuda porque já tem tudo no contexto: o alerta, o diagnóstico e a ação.

| Seção do post-mortem | De onde a IA tira |
| --- | --- |
| Linha do tempo | Horários do alerta, das ações e da recuperação (logs, chat) |
| Impacto | Métricas de erro e latência no período |
| Causa raiz | Diagnóstico do agente + runbook |
| Ações | Comandos executados e aprovados |
| Aprendizados | Rascunho para o time revisar (*blameless*) |

> ✅ **Checkpoint**: a IA escreve o **rascunho**; o time revisa. Post-mortem sem revisão humana vira ficção bem formatada.

---

## ⚠️ Pegadinhas

- **"Comando exato" que não está no documento.** Como o runbook está incompleto, o agente completa com o que sabe (provavelmente algo com `pg_terminate_backend`). Pode até estar certo, mas não é **do runbook**. Peça na tarefa: "se o runbook não tiver o comando, diga isso explicitamente".
- **Path traversal.** O `service_name` vem do LLM e entra direto no caminho. Um alerta com texto malicioso pode levar o agente a pedir `service_name="x/../../README"`, e a tool monta `data/runbook_x/../../README.md`. O prefixo e o sufixo `.md` atrapalham o ataque (no Linux, a pasta `runbook_x` precisaria existir), mas no Windows o caminho é normalizado antes e já escapa de `data/`. O padrão é perigoso: valide contra uma lista de serviços conhecidos.
- **Runbook desatualizado.** O agente segue o documento com toda a confiança. Se o runbook manda reiniciar um serviço que não existe mais, o agente manda também. RAG herda a qualidade da documentação.
- **Post-mortem com fatos inventados.** Sem horários reais no contexto, a IA cria uma linha do tempo plausível. Passe os eventos reais ou peça marcadores "[preencher]".

---

## 🧪 Exercício

1. **Complete o runbook** com uma seção "🛠️ Remediação": a consulta que encerra conexões ociosas há mais de 10 minutos (`pg_terminate_backend` sobre `pg_stat_activity` filtrando `state = 'idle'`) e a correção definitiva (pool de conexões na aplicação ou PgBouncer). Rode o lab de novo e compare as respostas.
2. **Proteja a tool:** `ALLOWED = {"db"}` e `if service_name not in ALLOWED: return "serviço desconhecido"`.
3. **Busca semântica:** coloque 3 runbooks em `data/` e troque a busca por chave por similaridade entre o texto do alerta e o título de cada runbook, como no [módulo 04](../../../modulo04-criacao-agentes-autonomos/03-memoria-e-reflexao-em-agentes-autonomos/docs/02-memoria-semantica.md).

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Recuperação por chave | [`labs/lab10_remediation.py`](../labs/lab10_remediation.py) | `consult_runbook`, nome do arquivo |
| Base de conhecimento | [`data/runbook_db.md`](../data/runbook_db.md) | Onde o documento termina |
| Persona | [`core/agents.py`](../core/agents.py) | `get_sre_knowledge_agent` ("baseada em documentação oficial") |

---

⬅️ Anterior: [00 · Por onde começar](./00-START-HERE.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [02 · Guardrails: dry-run e human-in-the-loop](./02-guardrails-dry-run-e-hitl.md)**
