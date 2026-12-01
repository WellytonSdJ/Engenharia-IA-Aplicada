# Documentação — 01-discovery-e-refinamento

Primeiro projeto do módulo 05. Ele não tem aplicação: tem **prompts versionados**, dados e as saídas que o LLM produziu. A ideia é usar a IA **antes do código**, como uma camada de refinamento que reduz ambiguidade: estressar o requisito do Pix Agendado, desenhar o fluxo em Mermaid, padronizar as mensagens de erro e transformar feedback bruto em backlog.

> **Estado atual:** 5 prompts em `prompts/`, 4 saídas em `report/`, 3 arquivos de dados em `data/`. Não há testes: não há código executável.

Comece por [00-START-HERE.md](./00-START-HERE.md).

---

## Documentos deste projeto

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./00-START-HERE.md) | O que é o módulo, a pergunta da unidade, trilha de leitura, mapa dos arquivos e como reproduzir |
| [01-refinamento-de-requisitos-com-ia.md](./01-refinamento-de-requisitos-com-ia.md) | Rubber ducking estruturado: system instructions, unhappy paths, estados de UI e prompts versionados |
| [02-fluxos-com-mermaid.md](./02-fluxos-com-mermaid.md) | Diagrama como código: `graph TD`, nós, decisões, `classDef` e o erro de sintaxe que a IA comete |
| [03-ux-writing-com-ia.md](./03-ux-writing-com-ia.md) | Style guide em prompt (blameless, resolutivo, glossário) e saída como dicionário i18n |
| [04-temperature-e-safety-settings.md](./04-temperature-e-safety-settings.md) | O que é temperature, quando usar 0, e o que são os safety settings |
| [05-data-discovery-do-feedback-ao-backlog.md](./05-data-discovery-do-feedback-ao-backlog.md) | Pipeline de dois prompts: sanitizar PII/ruído e destilar backlog com schema JSON |
| [06-glossario.md](./06-glossario.md) | Termos novos do projeto |

## O que já está documentado antes (não repetido aqui)

| Documento | Conteúdo |
| --- | --- |
| [modulo02 / 02-structured-output.md](../../../modulo02-integracao-apis-llms/03-medical-appointment/docs/02-structured-output.md) | Structured output com schema Zod **no código**. Aqui o mesmo princípio aparece só no prompt |
| [modulo02 / 01-prompt-chaining.md](../../../modulo02-integracao-apis-llms/03-medical-appointment/docs/01-prompt-chaining.md) | Encadear prompts, a saída de um vira entrada do outro. O pipeline sanitizer → distiller é isso, feito à mão |
| [modulo02 / 01-prompt-injection.md](../../../modulo02-integracao-apis-llms/05-safeguard-prompt-injection/docs/01-prompt-injection.md) | Por que dado de usuário dentro do prompt é perigoso (relevante para o dataset de feedbacks) |

---

## Contexto do projeto

| Tecnologia | Papel neste projeto |
| --- | --- |
| Google AI Studio + Gemini | **Nova.** Playground onde os prompts foram rodados (system instructions, temperature, structured output) |
| Mermaid.js | **Nova.** Linguagem de texto que vira fluxograma |
| JSON como formato de saída | Já existia (structured output no módulo 02); aqui é exigido só pelo prompt |
| Markdown | Formato dos prompts versionados |

---

**➡️ Próximo passo: [00 · Por onde começar](./00-START-HERE.md)**
