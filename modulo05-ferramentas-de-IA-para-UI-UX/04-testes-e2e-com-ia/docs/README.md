# Documentação — 04-testes-e2e-com-ia

Este projeto nasce como cópia do [`03-agentes-de-codigo-com-openspec`](../../03-agentes-de-codigo-com-openspec/): mesmo monorepo Nx, mesma API, mesmo front, mesmos changes OpenSpec. Nada disso é re-explicado aqui.

O que esta unidade acrescenta é **teste de ponta a ponta com IA**, na mesma tela (`/event/new`), de três formas: um teste Cypress tradicional que o agente escreveu a partir de um change OpenSpec, um teste em linguagem natural com `cy.prompt`, e o agente operando o navegador pelo **Playwright MCP**.

> **Estado atual:** 2 specs Cypress (`event-registration.cy.ts`, 2 cenários; `event-registration-ai.cy.ts`, 1 cenário), 3 snapshots do Playwright MCP. O change `create-event-tests` está **ativo** (não arquivado) e com as tasks desmarcadas (ver doc 01).

Comece por [00-START-HERE.md](./00-START-HERE.md).

---

## Documentos deste projeto

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./00-START-HERE.md) | O que muda nesta unidade, trilha, mapa do código e como rodar |
| [01-cypress-tradicional-via-openspec.md](./01-cypress-tradicional-via-openspec.md) | O change de testes, a "regra de ouro", Cypress no Nx, seletores e onde o change e o código divergiram |
| [02-cy-prompt.md](./02-cy-prompt.md) | Teste em linguagem natural: como funciona, cache, self-healing, custo e quando usar |
| [03-playwright-mcp.md](./03-playwright-mcp.md) | O agente vendo a página como árvore de acessibilidade (`ref=eN`) para explorar, testar e depurar |
| [04-glossario.md](./04-glossario.md) | Termos novos da unidade |

## O que já está documentado antes (não repetido aqui)

| Documento | Conteúdo |
| --- | --- |
| [03 / 02-openspec.md](../../03-agentes-de-codigo-com-openspec/docs/02-openspec.md) | Change, proposal, design, tasks, delta spec, archive |
| [03 / 01-monorepo-nx-e-contrato-compartilhado.md](../../03-agentes-de-codigo-com-openspec/docs/01-monorepo-nx-e-contrato-compartilhado.md) | Nx, targets inferidos e plugins |
| [03 / 03-feature-fullstack-guiada-por-spec.md](../../03-agentes-de-codigo-com-openspec/docs/03-feature-fullstack-guiada-por-spec.md) | O formulário reativo de evento que é testado aqui |
| [modulo03 / 02-pipeline-playwright-agents.md](../../../modulo03-mcp-na-pratica/03-dev-instructions-agents/docs/02-pipeline-playwright-agents.md) | Planner → generator → healer de testes Playwright |
| [modulo02 / 04-testes-e2e-injecao-dependencia.md](../../../modulo02-integracao-apis-llms/01-smart-model-router-gateway/docs/04-testes-e2e-injecao-dependencia.md) | Testes E2E de API (lado servidor) |

---

## Contexto do projeto

| Tecnologia | Papel neste projeto |
| --- | --- |
| Cypress 15 | **Nova.** Runner E2E no navegador (`cy.visit`, `cy.get`, `should`) |
| `@nx/cypress` | **Novo.** Plugin que cria os targets `e2e`/`open-cypress` a partir do `cypress.config.ts` |
| `cy.prompt` | **Novo.** Comando do Cypress que transforma frases em comandos com IA; exige Cypress Cloud |
| Playwright MCP | **Novo.** Servidor MCP que deixa o agente abrir páginas, clicar e ler a árvore de acessibilidade |
| Playwright | Já existia (esqueleto do Nx); continua lá, ao lado do Cypress |
| OpenSpec | Já existia; agora usado para um change **de testes** |

---

⬅️ Anterior: [03 · Glossário](../../03-agentes-de-codigo-com-openspec/docs/04-glossario.md) · **➡️ Próximo passo: [00 · Por onde começar](./00-START-HERE.md)**
