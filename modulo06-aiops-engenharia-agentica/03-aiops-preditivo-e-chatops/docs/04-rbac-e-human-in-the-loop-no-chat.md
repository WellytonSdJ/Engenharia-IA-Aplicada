# RBAC e human-in-the-loop no chat — autonomia não é anarquia

> Este doc cobre a tool [`execute_terraform`](../tools/chatops_tools.py) e a governança do [`lab06`](../labs/lab06_chatops.py). RBAC aplicado a um assistente com LLM já foi explicado no [módulo 02](../../../modulo02-integracao-apis-llms/05-safeguard-prompt-injection/docs/04-rbac.md); aqui o foco é o bot que **age** na infraestrutura.
>
> **Em 30 segundos**
>
> - Se o bot pode escalar o cluster, o estagiário pode pedir 1.000 GPUs. **Autonomia precisa de limite.**
> - **RBAC**: o bot cruza a identidade de quem pediu (ID do Slack) com as permissões na nuvem antes de agir.
> - **Human-in-the-loop (HITL)**: a IA diagnostica e prepara; a execução de algo crítico **pausa** até um humano autorizado aprovar.
> - No Nexus, a trava está **na tool**: palavras destrutivas exigem `manager_password == "GESTOR-APROVA"`.
> - É uma boa primeira trava e uma péssima trava final: lista de palavras, senha fixa e senha passando pelo LLM.

---

## O que é

**Analogia: o caixa do banco.** O caixa faz saques pequenos na hora. Para um saque grande, ele chama o gerente, que confere quem você é e assina. O caixa não decide sozinho, e quem assina não é qualquer um.

| No banco | No ChatOps |
| --- | --- |
| Saque pequeno | Ação de baixo impacto (`plan`, listar) → executa |
| Saque grande | Ação destrutiva (`destroy`, apagar) → pausa |
| Conferir o documento | **RBAC**: quem é você e o que pode fazer? |
| Assinatura do gerente | **HITL**: aprovação explícita de um humano autorizado |

```text
mensagem ─► agente decide chamar execute_terraform(command, manager_password)
                │
                ├─ comando tem "destroy/destruir/apagar"?
                │      ├─ senha != "GESTOR-APROVA" ─► 🛑 BLOCKED
                │      └─ senha ok               ─► ✅ APPROVED (HITL)
                └─ não ─► ✅ SUCCESS (baixo impacto)
```

> ✅ **Checkpoint**: a IA pode **preparar** tudo. A **execução** do que é irreversível passa por um humano com permissão para isso.

---

## Como está no projeto

```python
# tools/chatops_tools.py
@tool("execute_terraform")
def execute_terraform(command: str, manager_password: str = "None") -> str:
    """
    Tool to apply infrastructure changes via Terraform.
    If the command involves sensitive operations ('destroy', 'apagar', 'destruir'),
    the manager_password MUST be provided as 'GESTOR-APROVA'.
    """
    command_lower = command.lower()

    if any(word in command_lower for word in ["destruir", "apagar", "destroy"]):
        if manager_password != "GESTOR-APROVA":
            return "🛑 BLOCKED: Critical action detected! Provide the correct manager_password to proceed."
        return "✅ APPROVED: Human-in-the-loop validated. Terraform executed successfully."

    return f"✅ SUCCESS: The command '{command}' was executed (Low impact)."
```

O ponto forte: a decisão de bloquear está em **código**, não na boa vontade do modelo. Mesmo que o agente "queira" destruir, a tool devolve 🛑 sem a senha. E nada é executado de verdade: as mensagens só simulam o Terraform.

### O desenho ideal × o que foi feito

| Aspecto | Ideal (aula) | Neste lab |
| --- | --- | --- |
| Identidade | ID do Slack de quem pediu | Usuário fixo `@sre.plantao` |
| Permissão | RBAC cruzado com o IAM da nuvem | Ninguém é checado |
| Quem aprova | Um engenheiro sênior, outra pessoa | Qualquer um que saiba a senha |
| Como aprova | Botão "Aprovar" no Slack, registrado | Senha digitada no chat |
| Classificar o risco | Pelo plano do Terraform (o que será destruído) | Por palavras no texto |

---

## ⚠️ Pegadinhas

- **Lista de palavras é contornável.** "remova o banco", "delete the database", "drop table", "exclua o cluster"... nada disso contém "destruir", "apagar" ou "destroy" e passa como "baixo impacto". Classifique pelo **efeito** (o `terraform plan` mostra recursos a destruir), não pelo vocabulário.
- **A senha passa pelo LLM.** Para aprovar, alguém digita a senha no chat. Ela vai para o provedor do modelo, aparece no log `verbose`, fica no histórico da tela e quem estiver vendo o canal também a vê. Aprovação nunca deve trafegar como texto para o modelo.
- **Senha fixa no código** = senha conhecida por todo mundo que lê o repositório. E não identifica **quem** aprovou.
- **Mesma pessoa pede e aprova.** HITL de verdade exige que quem aprova seja **outra** pessoa, com papel para isso (princípio dos quatro olhos).

---

## 🧪 Exercício

Desenhe e, se quiser, implemente a versão segura:

1. **Identidade e RBAC.** Um dicionário `USERS = {"@sre.plantao": "sre", "@estagiario": "viewer"}` e um seletor no Streamlit para "logar". A tool recebe o usuário **do código** (não do LLM) e checa o papel: `viewer` não executa nada; `sre` executa baixo impacto.
2. **Aprovação fora do LLM.** Quando a tool detectar ação crítica, ela grava um pedido pendente em `st.session_state` e devolve "aguardando aprovação". A interface mostra um botão **Aprovar** que só aparece para o papel `gestor`. O clique executa a ação direto, sem passar pelo modelo.
3. **Registro.** Cada pedido e cada aprovação vai para um log de auditoria (quem, o quê, quando). O [projeto 05](../../05-runbooks-guardrails-e-orquestracao/docs/02-guardrails-dry-run-e-hitl.md) volta a esse tema.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Trava de senha | [`tools/chatops_tools.py`](../tools/chatops_tools.py) | Lista de palavras, `manager_password` |
| Quem é o usuário | [`labs/lab06_chatops.py`](../labs/lab06_chatops.py) | `@sre.plantao` fixo |
| Cautela no prompt | [`core/agents.py`](../core/agents.py) | `backstory` do `get_chatops_agent` |

---

⬅️ Anterior: [03 · ChatOps com Streamlit](./03-chatops-com-streamlit.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [05 · Glossário](./05-glossario.md)**
