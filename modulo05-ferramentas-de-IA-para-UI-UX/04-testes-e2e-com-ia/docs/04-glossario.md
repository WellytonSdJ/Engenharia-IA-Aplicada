# Glossário — 04-testes-e2e-com-ia

Termos já cobertos no [glossário do projeto 03](../../03-agentes-de-codigo-com-openspec/docs/04-glossario.md) (OpenSpec, Nx, targets) e no do [projeto 02](../../02-prototipacao-e-design-to-code/docs/06-glossario.md) (ARIA, nome acessível) não são repetidos aqui. Os agentes de teste Playwright estão no [glossário do módulo 03, projeto 03](../../../modulo03-mcp-na-pratica/03-dev-instructions-agents/docs/03-glossario.md).

---

## Testes E2E

| Termo | Definição |
| --- | --- |
| **E2E (ponta a ponta)** | Teste que usa a aplicação inteira pelo navegador, como um usuário. |
| **Cypress** | Runner de testes E2E que roda dentro do navegador. |
| **Spec (Cypress)** | Arquivo de teste `*.cy.ts`. Não confundir com a spec do OpenSpec. |
| **`cy.visit` / `cy.get` / `.type` / `.click`** | Abrir rota, achar elemento, digitar, clicar. |
| **`should`** | Asserção que repete até passar ou estourar o timeout. |
| **Retry automático** | Comandos do Cypress esperam o elemento/estado em vez de falhar na hora. |
| **`baseUrl`** | URL base; `cy.visit('/x')` vira `baseUrl + /x`. |
| **`data-cy`** | Atributo dedicado a testes, estável frente a mudanças de estilo. |
| **`cy.intercept`** | Intercepta/simula requisições HTTP no teste. |
| **`nxE2EPreset`** | Configuração padrão do Nx para Cypress/Playwright. |
| **Regra de ouro (deste change)** | Critério de aceite: usar só comandos tradicionais do Cypress, sem IA no teste. |

---

## Testes com IA

| Termo | Definição |
| --- | --- |
| **`cy.prompt`** | Comando do Cypress que transforma passos em linguagem natural em comandos, com IA. |
| **Cypress Cloud** | Serviço da Cypress; necessário para o `cy.prompt` (guarda o cache do código gerado). |
| **`projectId`** | Identificador do projeto no Cypress Cloud (aqui, via `CYPRESS_PROJECT_ID`). |
| **Cache de prompt** | Código gerado na primeira execução e reutilizado nas seguintes sem chamar a IA. |
| **Self-healing (autocura)** | Regenerar um passo quando o seletor em cache falha. |
| **Asserção por intenção** | Verificação descrita em frase ("a success message is visible"), sem seletor exato. |

---

## Playwright MCP

| Termo | Definição |
| --- | --- |
| **Playwright MCP** | Servidor MCP que expõe tools de navegador (navegar, clicar, digitar, snapshot) a um agente. |
| **Árvore de acessibilidade** | Representação da página por papéis e nomes acessíveis, usada por leitores de tela. |
| **Snapshot de acessibilidade** | A árvore serializada em YAML que o agente recebe. |
| **`ref=eN`** | Referência temporária a um elemento do snapshot, usada pelo agente para agir. |
| **Role (papel)** | Tipo do elemento na árvore: `textbox`, `spinbutton`, `button`, `link`... |
| **Nome acessível** | Texto que identifica o elemento na árvore (vem de `<label>`, `aria-label`, `aria-labelledby`). |

---

⬅️ Anterior: [03 · Playwright MCP](./03-playwright-mcp.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: projeto 05, [Por onde começar](../../05-ia-integrada-ao-app/docs/00-START-HERE.md)**
