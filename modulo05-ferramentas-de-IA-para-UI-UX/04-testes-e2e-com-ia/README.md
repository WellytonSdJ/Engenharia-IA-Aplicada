# 04 — Testes E2E com IA (CFP Platform v1)

Cópia do [projeto 03](../03-agentes-de-codigo-com-openspec/) (mesma API NestJS, mesmo front Angular, mesmas specs) com uma camada nova: **testes de ponta a ponta da tela de cadastro de evento (`/event/new`), escritos de três jeitos**.

| Jeito | Arquivo | Quem escreve o teste |
| --- | --- | --- |
| Cypress tradicional | `frontend-e2e/cypress/e2e/event-registration.cy.ts` | O agente, a partir do change OpenSpec `create-event-tests` |
| `cy.prompt` | `frontend-e2e/cypress/e2e/event-registration-ai.cy.ts` | A IA do Cypress, em tempo de execução, a partir de frases |
| Playwright MCP | `.playwright-mcp/*.yml` | O agente navega no browser real e "lê" a página |

## Como rodar

```bash
npm install
npx nx serve frontend                     # API + front (deixe rodando)
cd frontend-e2e && npx cypress open       # abre o Cypress e escolha o spec
```

> O `cy.prompt` exige um projeto no **Cypress Cloud**: defina `CYPRESS_PROJECT_ID` (ver `frontend-e2e/cypress.config.ts`) e faça login no Cypress. O teste tradicional roda sem isso.

O resto do projeto (API, front, OpenSpec) está documentado no [projeto 03](../03-agentes-de-codigo-com-openspec/docs/README.md). Documentação desta unidade em [`docs/`](./docs/README.md).
