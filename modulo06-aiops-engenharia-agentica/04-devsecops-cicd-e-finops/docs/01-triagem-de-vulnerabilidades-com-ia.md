# Triagem de vulnerabilidades com IA — achar o backdoor no meio do ruído

> Este doc cobre o [`lab07`](../labs/lab07_devsecops.py) e o arquivo [`data/trivy.json`](../data/trivy.json). Antes, leia o padrão "tool que lê arquivo" no [00 · Por onde começar](./00-START-HERE.md#o-padrão-dos-três-labs-tool-que-lê-llm-que-interpreta).
>
> **Em 30 segundos**
>
> - Scanners (Trivy, Snyk) geram centenas de alertas "Critical/High". A maioria é teórica: biblioteca vulnerável que o seu código nem executa. Isso é **fadiga de alertas**.
> - O agente atua como um analista sênior: separa **ruído** de **risco explorável**.
> - Caso de estudo: **CVE-2024-3094**, o backdoor inserido de propósito no XZ Utils (`liblzma`). Não é bug: é invasão.
> - No Nexus, a tool só lê o JSON do Trivy; quem faz a triagem é o LLM.
> - IA também serve como **pré-auditor** de compliance (SOC 2, ISO 27001), deixando as evidências organizadas.

---

## O que é

**Analogia: o pronto-socorro em dia de enchente.** Chegam 500 pessoas. A maioria tem arranhões; algumas têm fratura; uma está tendo um infarto. A **triagem** não trata ninguém, mas decide a ordem. Errar a ordem mata quem está infartando enquanto se fazem curativos.

```text
scan da imagem ─► 500 alertas ─► triagem ─┬─► 1 ameaça ativa (backdoor)     → agir AGORA
                                          ├─► algumas exploráveis no seu uso → sprint
                                          └─► centenas teóricas / sem exploit → backlog / aceitar
```

| Sinal na triagem | Pergunta que o analista faz |
| --- | --- |
| Severidade (CVSS) | Quão grave é no pior caso? |
| Existe exploit público? Está sendo explorada? | Alguém consegue usar isso hoje? |
| O pacote é usado em runtime? | O código vulnerável roda na minha aplicação? |
| Tem versão corrigida? | Dá para resolver com um upgrade? |
| Natureza | Bug acidental ou código **malicioso**? |

### CVE-2024-3094: por que é diferente

Em 2024, alguém que ganhou a confiança dos mantenedores ao longo de anos inseriu código malicioso nos tarballs de release do **XZ Utils** (versões 5.6.0 e 5.6.1). Em certas distribuições, a `liblzma` comprometida é carregada pelo `sshd`, e o backdoor permitia acesso remoto a quem tivesse a chave do atacante. Foi descoberto por acaso, por um engenheiro que estranhou um login SSH meio segundo mais lento.

| Vulnerabilidade comum | CVE-2024-3094 |
| --- | --- |
| Erro de programação | Código malicioso inserido de propósito |
| Risco depende de alguém achar e explorar | O atacante **já tem** a chave de entrada |
| Prioridade pela severidade | Prioridade máxima independentemente do resto |
| Exemplo de ataque | **Cadeia de suprimentos** (*supply chain*) |

> ✅ **Checkpoint**: triagem não é ordenar por "Critical". É perguntar "isso é explorável **aqui**, **agora**?". Um backdoor responde "sim" para tudo.

---

## Como está no projeto

```python
# labs/lab07_devsecops.py
trivy_report_path = os.path.join(PROJECT_ROOT, "data", "trivy.json")

# --- TOOL DEFINITION ---
@tool("analyze_trivy_report")
def analyze_trivy_report(file_path: str) -> dict:
    """Reads a Trivy security scan JSON report and returns its raw data."""
    with open(file_path, 'r', encoding='utf-8') as file:
        return json.load(file)

# --- AGENT & TASK CONFIGURATION ---
agent = get_devsecops_agent(tools=[analyze_trivy_report])

task_audit_security = Task(
    description=f"""
    Analise o relatório de segurança real em '{trivy_report_path}'. 
    Filtre o ruído e identifique se há alguma ameaça crítica de Backdoor (como a CVE-2024-3094). 
    Gere um relatório executivo explicando o risco e o plano de ação imediato.""",
    expected_output="Relatório priorizado com foco em ameaças reais e exploráveis.",
    agent=agent
)
```

| Linha-chave | Por quê |
| --- | --- |
| `os.path.join(PROJECT_ROOT, "data", ...)` | Caminho absoluto: o lab funciona de qualquer pasta |
| A tarefa passa o caminho para o agente | O agente chama a tool com esse `file_path` |
| `-> dict` com `json.load` | O JSON inteiro volta para o contexto do modelo |
| "como a CVE-2024-3094" na tarefa | Dá ao agente a pista do que procurar (e enviesa o resultado, veja as pegadinhas) |

O relatório tem três achados, de propósito em níveis diferentes:

| ID | Pacote | Severidade | Leitura esperada |
| --- | --- | --- | --- |
| CVE-2024-3094 | `liblzma5` 5.6.0-1 | CRITICAL | **Backdoor**: ação imediata |
| CVE-2023-45853 | `zlib1g` | HIGH | Overflow no minizip; relevante só se a app usa essa parte |
| CVE-2022-123 | `nginx` | LOW | DoS em HTTP/2; ruído para esta imagem Python |

### Compliance as code, versão auditoria

A mesma leitura vale para auditorias (SOC 2, ISO 27001): juntar evidências (scans, configs, logs de acesso) é manual e lento. Um agente pode atuar como **pré-auditor** contínuo: lê os artefatos, aponta o que falta e organiza as evidências antes do auditor humano chegar. O lab não implementa isso; o padrão "tool lê artefato, LLM organiza" é o mesmo.

---

## ⚠️ Pegadinhas

- **A versão "corrigida" do JSON é uma armadilha.** O `trivy.json` diz `FixedVersion: "5.6.1-1"`, mas a 5.6.1 **também** tinha o backdoor. A correção real foi voltar para a linha 5.4.x (o Debian publicou `5.6.1+really5.4.5`). Se o agente recomendar "atualize para 5.6.1", ele leu o dado certinho, e o dado está errado. Confira recomendações críticas na fonte oficial do aviso.
- **Pista na tarefa enviesa o resultado.** A tarefa já cita a CVE-2024-3094. O agente vai "achá-la" mesmo que você troque o JSON por outro relatório. Para testar a triagem de verdade, tire a pista.
- **Escala.** O arquivo tem 3 itens e as slides falam em dezenas ou centenas. Um scan real despejado inteiro no prompt estoura o contexto. Filtre em código antes (exercício).
- **Mock que inventa CVE.** O `triage_security_vulnerabilities` de `governance_tools.py` devolve uma "CVE-2024-5678 em lib-xml" que não está no relatório. Tool mock em produção é desinformação com cara de análise.

---

## 🧪 Exercício

Pré-filtre em código e deixe o LLM só com o que importa:

```python
# exemplo de exercício (não está no projeto)
def prefilter(report: dict) -> list[dict]:
    """Keep only CRITICAL/HIGH findings, with the fields the analyst needs."""
    keep = []
    for result in report.get("Results", []):
        for v in result.get("Vulnerabilities", []):
            if v["Severity"] in ("CRITICAL", "HIGH"):
                keep.append({k: v.get(k) for k in ("VulnerabilityID", "PkgName", "InstalledVersion", "FixedVersion", "Severity", "Title")})
    return keep
```

Faça a tool devolver `prefilter(json.load(file))`. Depois rode o Trivy de verdade numa imagem sua (`trivy image --format json -o data/trivy.json <imagem>`) e veja quantos itens sobram.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Tool que lê o scan | [`labs/lab07_devsecops.py`](../labs/lab07_devsecops.py) | `analyze_trivy_report`, caminho absoluto |
| Dados do scan | [`data/trivy.json`](../data/trivy.json) | Os 3 achados e o `FixedVersion` do XZ |
| Persona do analista | [`core/agents.py`](../core/agents.py) | `get_devsecops_agent` |
| Mock para contraste | [`tools/governance_tools.py`](../tools/governance_tools.py) | `triage_security_vulnerabilities` |

---

⬅️ Anterior: [00 · Por onde começar](./00-START-HERE.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [02 · CI/CD Copilot](./02-cicd-copilot.md)**
