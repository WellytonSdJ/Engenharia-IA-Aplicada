# Por onde começar

Quarto projeto do módulo 05. Ele começa como uma **cópia** do [projeto 03](../../03-agentes-de-codigo-com-openspec/docs/00-START-HERE.md) (mesmo `api/`, `frontend/`, `shared-types/`, `openspec/`) e acrescenta só testes E2E.

---

## O que estamos construindo e por quê

O 03 terminou com o agente implementando features a partir de specs, com testes **unitários**. Mas ninguém tinha aberto o navegador para ver se a tela de cadastro de evento funciona de ponta a ponta: digitar, clicar, a API responder, a mensagem aparecer.

> **"Como a IA ajuda a testar a tela de verdade, e o que muda conforme a gente dá mais autonomia a ela?"**

A unidade responde com uma escada de autonomia, sempre na mesma tela (`/event/new`):

| Degrau | A IA... | O teste é... | Doc |
| --- | --- | --- | --- |
| 1 | escreve o código de teste **uma vez**, guiada por um change | Cypress comum, determinístico, versionado | [01](./01-cypress-tradicional-via-openspec.md) |
| 2 | interpreta frases **a cada execução** (com cache) | `cy.prompt([...])`, em linguagem natural | [02](./02-cy-prompt.md) |
| 3 | **opera o navegador** e lê a página | uma sessão do agente (exploração, depuração) | [03](./03-playwright-mcp.md) |

---

## Trilha de leitura

| # | Documento | Por que ler |
| --- | --- | --- |
| 0 | Trilha do [projeto 03](../../03-agentes-de-codigo-com-openspec/docs/00-START-HERE.md#trilha-de-leitura) | OpenSpec, Nx e o formulário de evento |
| 1 | [01-cypress-tradicional-via-openspec.md](./01-cypress-tradicional-via-openspec.md) | O teste "normal", escrito pelo agente a partir de uma spec |
| 2 | [02-cy-prompt.md](./02-cy-prompt.md) | O mesmo teste em linguagem natural, e o preço disso |
| 3 | [03-playwright-mcp.md](./03-playwright-mcp.md) | O agente com olhos no navegador |
| 4 | [04-glossario.md](./04-glossario.md) | Consulta rápida |

---

## Mapa do código

Só o que é **novo ou mudou** em relação ao 03:

| Arquivo | Doc | O que faz |
| --- | --- | --- |
| [`openspec/changes/create-event-tests/`](../openspec/changes/create-event-tests/proposal.md) | 01 | Change ativo: proposal, design, delta spec e tasks dos testes |
| [`frontend-e2e/cypress.config.ts`](../frontend-e2e/cypress.config.ts) | 01, 02 | `nxE2EPreset`, `baseUrl`, `projectId` do Cypress Cloud |
| [`frontend-e2e/cypress/e2e/event-registration.cy.ts`](../frontend-e2e/cypress/e2e/event-registration.cy.ts) | 01 | Sucesso + formulário vazio, com `cy.get` |
| [`frontend-e2e/cypress/e2e/event-registration-ai.cy.ts`](../frontend-e2e/cypress/e2e/event-registration-ai.cy.ts) | 02 | O mesmo fluxo com `cy.prompt` |
| [`frontend-e2e/cypress/support/`](../frontend-e2e/cypress/support/e2e.ts) | 01 | Suporte gerado pelo Nx (comando de exemplo `login`) |
| [`.playwright-mcp/*.yml`](../.playwright-mcp/page-2026-04-05T23-23-05-990Z.yml) | 03 | Snapshots de acessibilidade capturados pelo agente |
| [`nx.json`](../nx.json), [`package.json`](../package.json), [`frontend-e2e/eslint.config.mjs`](../frontend-e2e/eslint.config.mjs) | 01 | Plugin `@nx/cypress`, deps `cypress` e `eslint-plugin-cypress` |

Nada saiu do projeto: o esqueleto Playwright (`frontend-e2e/playwright.config.ts`, `src/example.spec.ts`) continua lá, ao lado do Cypress.

---

## O fluxo em uma linha

```text
change create-event-tests ─► agente escreve event-registration.cy.ts ─► cy.get / should
"Type ... in the event name field" ─► cy.prompt ─► IA gera cy.get(...) ─► cache ─► self-heal se quebrar
agente + Playwright MCP ─► abre /event/new ─► snapshot (ref=e28...) ─► clica/digita por ref
```

---

## Como rodar e ver o que importa

```bash
npm install
npx nx serve frontend                    # terminal 1: API (3000) + front (4200)
cd frontend-e2e && npx cypress open      # terminal 2: escolha E2E → event-registration.cy.ts
```

1. Rode `event-registration.cy.ts`: dois testes verdes; no segundo, veja as 4 mensagens `.error-text`.
2. Abra o [snapshot](../.playwright-mcp/page-2026-04-05T23-23-05-990Z.yml) e compare com a tela: cada campo é uma linha com `ref`.
3. Com conta no Cypress Cloud e `CYPRESS_PROJECT_ID` definido, rode `event-registration-ai.cy.ts` duas vezes e compare o tempo da primeira com o da segunda (cache).

---

## 🧪 Exercícios

| Exercício | Onde |
| --- | --- |
| Fechar o change `create-event-tests` (tasks, caminho, archive) | [01 · Cypress tradicional](./01-cypress-tradicional-via-openspec.md#-exercício) |
| Exportar o código do `cy.prompt` e comparar com o teste tradicional | [02 · cy.prompt](./02-cy-prompt.md#-exercício) |
| Usar o Playwright MCP para escrever um teste do dashboard | [03 · Playwright MCP](./03-playwright-mcp.md#-exercício) |

---

⬅️ Anterior: [Documentação](./README.md) · **➡️ Próximo passo: [01 · Cypress tradicional via OpenSpec](./01-cypress-tradicional-via-openspec.md)**
