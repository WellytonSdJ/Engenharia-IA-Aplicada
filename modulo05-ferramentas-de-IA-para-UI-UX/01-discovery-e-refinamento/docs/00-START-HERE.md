# Por onde começar

Este é o primeiro projeto do **módulo 05 — Ferramentas de IA para UI/UX**. Os módulos 02 a 04 colocaram o LLM **dentro** do software (gateways, grafos, agentes). Este módulo vira a câmera: a IA como **ferramenta de quem constrói produto**, do refinamento do requisito até o front-end em produção.

---

## O que estamos construindo e por quê

O módulo segue um produto do começo ao fim:

| Projeto | Fase do produto | Pergunta |
| --- | --- | --- |
| **01 (este)** | Discovery | "O requisito está pronto para virar código?" |
| [02](../../02-prototipacao-e-design-to-code/docs/00-START-HERE.md) | Prototipação | "Como sair do design para o código sem perder o design system?" |
| [03](../../03-agentes-de-codigo-com-openspec/docs/00-START-HERE.md) | Desenvolvimento | "Como um agente implementa uma feature fullstack a partir de uma spec?" |
| [04](../../04-testes-e2e-com-ia/docs/00-START-HERE.md) | Qualidade | "Como a IA ajuda a testar a tela de ponta a ponta?" |
| [05](../../05-ia-integrada-ao-app/docs/00-START-HERE.md) | Produto com IA | "Como colocar uma chamada de LLM dentro do app, do jeito certo?" |

A pergunta desta unidade:

> **"Antes de abrir o editor, o que a IA pode fazer para o requisito chegar redondo?"**

O ponto de partida é um ticket de 6 linhas, o [briefing do Pix Agendado](../docs/refinement/briefing-bruto.md). Parece pronto. Não está: não fala de autenticação, de limite noturno, de saldo futuro, de tela vazia... A unidade usa o LLM para achar esses buracos e, depois, para organizar dados de usuários.

| Etapa | O que faz | Por quê |
| --- | --- | --- |
| Refinamento | Arquiteto virtual lista riscos, estados de UI e regras conflitantes | Achar o caminho infeliz **antes** do bug |
| Fluxo em Mermaid | Transforma a análise em fluxograma versionável | Todo mundo valida a lógica olhando um desenho |
| UX writing | Gera as mensagens de erro e sucesso num JSON padronizado | Tom consistente e pronto para i18n |
| Data discovery | Limpa feedbacks (PII, lixo) e gera backlog priorizado | Decidir com evidência, não com achismo |

---

## Trilha de leitura

Cada doc tem um bloco **"Em 30 segundos"** no topo e **checkpoints** ao longo do texto. Com pouco tempo, leia só esses dois.

| # | Documento | Por que ler |
| --- | --- | --- |
| 0 | Trilha do [módulo 02, projeto 03](../../../modulo02-integracao-apis-llms/03-medical-appointment/docs/00-START-HERE.md) (opcional) | Prompt chaining e structured output no código; aqui eles aparecem "à mão" |
| 1 | [01-refinamento-de-requisitos-com-ia.md](./01-refinamento-de-requisitos-com-ia.md) | O tema da unidade: o LLM como rubber duck que estressa o requisito |
| 2 | [02-fluxos-com-mermaid.md](./02-fluxos-com-mermaid.md) | Da análise em texto para um fluxograma que mora no repositório |
| 3 | [03-ux-writing-com-ia.md](./03-ux-writing-com-ia.md) | Um style guide inteiro dentro de um prompt |
| 4 | [04-temperature-e-safety-settings.md](./04-temperature-e-safety-settings.md) | O botão que separa "criativo" de "repetível" |
| 5 | [05-data-discovery-do-feedback-ao-backlog.md](./05-data-discovery-do-feedback-ao-backlog.md) | Dois prompts em sequência que viram backlog |
| 6 | [06-glossario.md](./06-glossario.md) | Consulta rápida |

---

## Mapa dos arquivos

Não há `src/`. Os arquivos, em ordem de uso:

| Arquivo | Etapa | O que é |
| --- | --- | --- |
| [`docs/refinement/briefing-bruto.md`](../docs/refinement/briefing-bruto.md) | Refinamento | Entrada: o ticket do PO |
| [`prompts/system-instructions-refinement.md`](../prompts/system-instructions-refinement.md) | Refinamento | System instructions do "arquiteto" |
| [`report/refinamento-pix-aula-1.md`](../report/refinamento-pix-aula-1.md) | Refinamento | Saída: riscos, estados de UI, primeiro fluxo |
| [`report/mermaid-detalhado-aula-2.md`](../report/mermaid-detalhado-aula-2.md) | Fluxo | Prompt de follow-up + fluxograma detalhado |
| [`prompts/ux-writing-system.md`](../prompts/ux-writing-system.md) | UX writing | System instructions do UX writer |
| [`report/ux-writer-aula-3.md`](../report/ux-writer-aula-3.md) | UX writing | Pedido de extração das mensagens |
| [`report/pt-BR.json`](../report/pt-BR.json) | UX writing | Saída: dicionário de mensagens |
| [`data/raw-feedbacks.json`](../data/raw-feedbacks.json) | Data discovery | Entrada: 6 tickets brutos |
| [`prompts/data-sanitizer.md`](../prompts/data-sanitizer.md) | Data discovery | Prompt 1: remove PII e ruído |
| [`data/sanitized-feedbacks.json`](../data/sanitized-feedbacks.json) | Data discovery | Saída 1: 3 tickets úteis |
| [`prompts/insights-distiller.md`](../prompts/insights-distiller.md) | Data discovery | Prompt 2: classifica e propõe ação |
| [`data/backlog.json`](../data/backlog.json) | Data discovery | Saída 2: backlog priorizado |
| [`prompts/readme-generator.md`](../prompts/readme-generator.md) | Bônus | Gerar o README do projeto a partir do repositório |

---

## O fluxo em uma linha

```text
ticket cru ─► [arquiteto] ─► riscos/estados ─► [Mermaid] ─► fluxo ─► [UX writer] ─► pt-BR.json
feedback bruto ─► [sanitizer] ─► feedback limpo ─► [distiller, temperature 0] ─► backlog.json
```

---

## Como reproduzir

Não tem `npm install`. Você precisa de um playground de LLM (Google AI Studio, Claude, ChatGPT...):

1. Abra uma conversa nova e cole o conteúdo de [`system-instructions-refinement.md`](../prompts/system-instructions-refinement.md) nas **system instructions**.
2. Mande o [briefing](../docs/refinement/briefing-bruto.md) como mensagem. Compare com [`refinamento-pix-aula-1.md`](../report/refinamento-pix-aula-1.md).
3. Na **mesma** conversa, mande o prompt do topo de [`mermaid-detalhado-aula-2.md`](../report/mermaid-detalhado-aula-2.md) e cole o resultado no [Mermaid Live Editor](https://mermaid.live) ou no preview de Markdown do VS Code.
4. Numa conversa nova, rode o [sanitizer](../prompts/data-sanitizer.md) com [`raw-feedbacks.json`](../data/raw-feedbacks.json); depois o [distiller](../prompts/insights-distiller.md) com a saída, **temperature 0**.

> 💡 Rode o passo 4 duas vezes com temperature 1 e duas com 0. Comparar as saídas ensina mais que qualquer explicação ([doc 04](./04-temperature-e-safety-settings.md)).

---

## 🧪 Exercícios

| Exercício | Onde está explicado |
| --- | --- |
| Gerar o README do projeto com o `readme-generator.md` | [01 · Refinamento](./01-refinamento-de-requisitos-com-ia.md#-exercício) |
| Rodar o refinamento num ticket **seu** do trabalho | [01 · Refinamento](./01-refinamento-de-requisitos-com-ia.md#-exercício) |
| Corrigir o nó que quebrou o diagrama | [02 · Mermaid](./02-fluxos-com-mermaid.md#-exercício) |
| Transformar os prompts em `.json` estruturado | [05 · Data discovery](./05-data-discovery-do-feedback-ao-backlog.md#-exercício) |

---

⬅️ Anterior: [Documentação](./README.md) · **➡️ Próximo passo: [01 · Refinamento de requisitos com IA](./01-refinamento-de-requisitos-com-ia.md)**
