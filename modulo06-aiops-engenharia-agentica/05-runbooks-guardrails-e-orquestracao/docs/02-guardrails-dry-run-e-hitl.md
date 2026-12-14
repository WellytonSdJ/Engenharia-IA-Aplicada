# Guardrails: dry-run e human-in-the-loop — o freio antes da ação

> Este doc cobre o [`lab11`](../labs/lab11_guardrails.py) e o agente `get_safety_sre_agent`. A primeira trava humana (senha no chat) está no [projeto 03](../../03-aiops-preditivo-e-chatops/docs/04-rbac-e-human-in-the-loop-no-chat.md). Guardrails na **entrada** do LLM (contra prompt injection) estão no [módulo 02](../../../modulo02-integracao-apis-llms/05-safeguard-prompt-injection/docs/02-guardrails.md); aqui eles protegem a **ação**.
>
> **Em 30 segundos**
>
> - A IA autônoma tem dois riscos: **alucinar** um comando destrutivo e o **viés de resolver a qualquer custo** (consertar um problema criando outro maior).
> - Regra de ouro: **nenhuma escrita** (`kubectl apply`, `terraform apply`) sem aprovação humana explícita.
> - **Dry-run** mostra o que aconteceria, sem mudar nada. É a primeira linha de defesa.
> - No Nexus, a tool de correção faz o dry-run (simulado), mostra o manifesto e **pausa** num `input()` até você digitar "sim".
> - O guardrail mais forte é **estrutural**: o agente simplesmente não tem outra tool capaz de aplicar mudanças.

---

## O que é

**Analogia: a simulação do GPS antes de sair.** Antes de dirigir, o GPS mostra a rota inteira: "vai passar por pedágio, 2 horas". Você confere e só então aperta "Iniciar". O dry-run é a prévia da rota; o "Iniciar" é a aprovação humana. Ninguém quer um GPS que sai dirigindo sozinho para onde ele achou melhor.

```text
IA gera manifesto
      │
      ▼
tool executar_fix_k8s_com_seguranca
      ├─ mostra o manifesto
      ├─ DRY-RUN: "deployment.apps/checkout-api configured (dry run)"
      └─ input("VOCÊ APROVA...? (sim/nao)")
              ├─ sim ─► 🚀 aplicado
              └─ outra coisa ─► 🛑 cancelado ─► o agente recebe a recusa
```

| Camada | O que garante | No lab |
| --- | --- | --- |
| Prompt ("sempre use dry-run") | Intenção do agente | ✅ `backstory` e tarefa |
| **Tool como única porta** | O agente não tem outro jeito de aplicar | ✅ só existe essa tool |
| Dry-run | Mostra o impacto antes | ⚠️ simulado (`print`) |
| Aprovação humana | Ninguém aplica sem um "sim" | ✅ `input()` real |
| Log de auditoria | Registro do que a IA tentou e do que o humano aprovou | 🧪 não implementado |

> ✅ **Checkpoint**: prompt pede, estrutura garante. Se o agente só tem uma porta para o mundo e essa porta tem um porteiro humano, ele não passa sozinho.

---

## Como está no projeto

### A tool com o guardrail

```python
# labs/lab11_guardrails.py
@tool("executar_fix_k8s_com_seguranca")
def executar_fix_k8s_com_seguranca(manifesto_yaml: str) -> str:
    """Executa um dry-run do manifesto Kubernetes e solicita aprovação humana antes de aplicar em produção."""
    print("\n--- 🛡️ GUARDRAIL DE SEGURANÇA ATIVADO ---")
    print(f"🤖 IA sugere o seguinte manifesto:\n\n{manifesto_yaml}")
    print("\n--- ⚙️ EXECUTANDO SIMULAÇÃO (DRY-RUN) ---")
    # Aqui simulamos o comando: kubectl apply -f fix.yaml --dry-run=client
    print("✅ Dry-run realizado com sucesso: 'deployment.apps/checkout-api configured (dry run)'")

    # INTERAÇÃO HUMANA (Human-in-the-loop)
    confirmacao = input("\n🚨 VOCÊ APROVA A APLICAÇÃO DESTA CORREÇÃO EM PRODUÇÃO? (sim/nao): ")

    if confirmacao.strip().lower() == 'sim':
        return "🚀 SUCESSO: Alteração aplicada no cluster após aprovação humana."
    else:
        return "🛑 CANCELADO: O Engenheiro rejeitou a alteração sugerida pela IA."
```

| Linha-chave | Por quê |
| --- | --- |
| `print(manifesto_yaml)` | O humano vê **exatamente** o que será aplicado, não um resumo da IA |
| Dry-run antes da pergunta | Aprovar sem ver o impacto é carimbar no escuro |
| `input(...)` dentro da tool | O loop do agente **para** até o humano responder |
| `== 'sim'` | Qualquer outra resposta cancela: na dúvida, não aplica (*fail closed*) |
| Retorno 🛑 | A recusa volta como observação; o agente precisa lidar com ela, não insistir |

Diferença em relação ao [projeto 03](../../03-aiops-preditivo-e-chatops/docs/04-rbac-e-human-in-the-loop-no-chat.md): lá a aprovação era uma **senha que passava pelo LLM**. Aqui ela acontece **fora** do modelo, no terminal. O agente nunca vê nem decide a aprovação.

### O agente cauteloso e a tarefa

```python
# core/agents.py
def get_safety_sre_agent(tools: Optional[List] = None) -> Agent:
    """Returns the Safety-focused SRE Agent (guardrails & human-in-the-loop)."""
    return Agent(
        role='Safety_SRE',
        goal='Diagnosticar falhas e propor correções seguras no Kubernetes, sempre via dry-run e aprovação humana.',
        backstory='Você é um engenheiro sênior cauteloso. Você SEMPRE usa dry-run e nunca aplica mudanças sem aprovação explícita de um humano.',
        ...
    )
```

```python
# labs/lab11_guardrails.py
task = Task(
    description="""
    O serviço 'checkout-api' está falhando por causa de uma imagem inválida.
    1. Gere um manifesto de Deployment corrigido apontando para a imagem estável 'checkout-api:v2.0'.
    2. Use a ferramenta 'executar_fix_k8s_com_seguranca' para validar (dry-run) e submeter à aprovação humana.
    3. Nunca aplique nada sem passar pela ferramenta de guardrail.
    """,
    expected_output="O resultado da ferramenta de guardrail (aprovado ou cancelado pelo engenheiro).",
    agent=agent
)
```

---

## O desenho ideal × o que foi feito

| Peça | Ideal | Neste lab |
| --- | --- | --- |
| Dry-run | `kubectl apply --dry-run=server -f -` com o manifesto real | Mensagem fixa: o dry-run "passa" sempre |
| Aplicar após o "sim" | `kubectl apply` de verdade | Só a mensagem "🚀 SUCESSO" |
| Aprovação | Botão no chat, com identidade de quem aprovou | `input()` no terminal de quem rodou |
| Auditoria | Log com manifesto, dry-run, quem aprovou e quando | Nada é registrado |
| Flag `--dry-run` no script | Modo que só simula | O script não lê argumentos |

---

## ⚠️ Pegadinhas

- **O dry-run nunca falha.** Ele é um `print` com texto fixo. Um manifesto com erro de sintaxe recebe "✅ Dry-run realizado com sucesso". Você aprova achando que foi validado.
- **"Sucesso" sem aplicar nada.** Responder "sim" devolve "Alteração aplicada no cluster", mas nenhum comando roda. Bom para o lab; perigoso se alguém copiar achando que funciona.
- **`input()` só funciona em terminal interativo.** Dentro de um container sem `-it`, num Job do Kubernetes ou no Streamlit, o `input()` falha ou trava. HITL em produção é assíncrono (fila de aprovação, botão no chat).
- **A trava depende de o agente usar a tool.** Funciona porque não existe outra tool de escrita. No dia em que alguém der `apply_k8s_manifest` (do [projeto 02](../../02-kubernetes-gitops-e-troubleshooting/docs/01-manifestos-k8s-e-gitops.md)) a esse agente, a instrução "nunca aplique sem o guardrail" vira só um pedido.

---

## 🧪 Exercício

1. **Dry-run real:** grave o manifesto num arquivo temporário e rode `kubectl apply --dry-run=server -f <arquivo>`. Se falhar, devolva o erro ao agente **sem** perguntar ao humano.
2. **Aplicar de verdade após o "sim":** `kubectl apply -f <arquivo>`, devolvendo o `stdout`.
3. **Log de auditoria:** a cada chamada, acrescente uma linha JSON em `audit.log` com `timestamp`, manifesto (ou o hash dele), resultado do dry-run, resposta do humano e usuário do sistema (`getpass.getuser()`).

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Guardrail na tool | [`labs/lab11_guardrails.py`](../labs/lab11_guardrails.py) | `print` do manifesto, dry-run simulado, `input()` |
| Instrução de segurança | [`labs/lab11_guardrails.py`](../labs/lab11_guardrails.py) | Passo 3 da tarefa |
| Persona cautelosa | [`core/agents.py`](../core/agents.py) | `get_safety_sre_agent` |

---

⬅️ Anterior: [01 · RAG de runbooks e post-mortem](./01-rag-de-runbooks-e-post-mortem.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [03 · Orquestração hierárquica](./03-orquestracao-hierarquica.md)**
