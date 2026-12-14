# Glossário — 05-runbooks-guardrails-e-orquestracao

Termos já cobertos nos glossários dos projetos [01](../../01-fundamentos-e-iac-copilot/docs/05-glossario.md) (CrewAI, `allow_delegation`, `Process.hierarchical`), [02](../../02-kubernetes-gitops-e-troubleshooting/docs/05-glossario.md) (`--dry-run`, MTTR), [03](../../03-aiops-preditivo-e-chatops/docs/05-glossario.md) (human-in-the-loop, quatro olhos) e [04](../../04-devsecops-cicd-e-finops/docs/04-glossario.md) (FinOps, backdoor) não são repetidos aqui. Embeddings estão no [glossário do módulo 04, projeto 03](../../../modulo04-criacao-agentes-autonomos/03-memoria-e-reflexao-em-agentes-autonomos/docs/06-glossario.md).

---

## Conhecimento e incidentes

| Termo | Definição |
| --- | --- |
| **Runbook / playbook** | Documento com o passo a passo para diagnosticar e resolver um tipo de incidente. |
| **Playbook vivo** | Runbook consultado por um agente durante o incidente, em vez de esquecido num wiki. |
| **Recuperação por chave** | Achar o documento por um identificador exato (nome do serviço). |
| **Recuperação semântica** | Achar o documento por significado, comparando embeddings. |
| **Post-mortem** | Relatório pós-incidente: linha do tempo, impacto, causa raiz, ações e aprendizados. |
| **Blameless** | Post-mortem focado no sistema e no processo, sem culpar pessoas. |
| **Circuito de remediação** | Alerta → diagnóstico → runbook → proposta → aprovação → execução. |
| **`pg_stat_activity`** | Visão do PostgreSQL com as conexões ativas e o estado de cada uma. |
| **`pg_terminate_backend`** | Função do PostgreSQL que encerra uma conexão pelo `pid`. |
| **Saturação de conexões** | Banco sem slots livres para novas conexões. |
| **Path traversal** | Ataque que usa `..` num caminho para ler arquivos fora da pasta permitida. |

---

## Guardrails

| Termo | Definição |
| --- | --- |
| **Guardrail de ação** | Trava que impede o agente de executar algo sem passar por verificação. |
| **Viés de resolução** | Tendência da IA de "resolver a qualquer custo", mesmo criando um problema maior. |
| **Dry-run** | Execução simulada que mostra o efeito sem aplicar a mudança. |
| **`--dry-run=server`** | Dry-run do `kubectl` validado pelo servidor da API (mais fiel que `client`). |
| **Guardrail estrutural** | Limite imposto pelas tools disponíveis, não pelo prompt. |
| **Aprovação síncrona** | O fluxo para e espera a resposta humana na hora (`input()`). |
| **Aprovação assíncrona** | O pedido fica pendente numa fila ou botão até alguém aprovar. |
| **Log de auditoria** | Registro imutável do que foi tentado, aprovado e executado, por quem e quando. |

---

## Orquestração

| Termo | Definição |
| --- | --- |
| **Orquestração hierárquica** | Um agente gerente distribui e consolida o trabalho dos especialistas. |
| **`manager_agent`** | Parâmetro da `Crew` que define o agente gerente no processo hierárquico. |
| **`manager_llm`** | Alternativa: só o modelo, e o CrewAI cria um gerente genérico. |
| **Delegação** | O gerente (ou um agente) passa uma subtarefa para outro agente. |
| **Delegação circular** | Agentes passando trabalho uns para os outros sem concluir. |
| **Incidente multidomínio** | Problema que envolve várias áreas ao mesmo tempo (SRE, segurança, custo). |
| **Game day** | Simulação planejada de desastre para treinar a resposta do time. |
| **ROI** | Retorno sobre o investimento: o ganho medido (tempo, dinheiro, risco). |
| **`memory=False`** | Crew sem memória persistente entre execuções. |

---

⬅️ Anterior: [03 · Orquestração hierárquica](./03-orquestracao-hierarquica.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: projeto 06, [Plataforma Nexus no Kubernetes](../../06-plataforma-nexus-no-kubernetes/docs/00-START-HERE.md)**
