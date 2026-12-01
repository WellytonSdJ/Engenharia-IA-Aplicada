# Documentação — 05-ia-integrada-ao-app

Último projeto do módulo 05. Até aqui, a IA foi **ferramenta de quem constrói**: refinou requisito, gerou tela, implementou feature, testou. Agora ela vira **parte do produto**: o Brag-Bot é um app Angular com SSR em que o usuário escreve um rascunho informal e recebe um *brag document* estruturado, gerado por um flow do **Genkit** no servidor.

> **Estado atual:** 1 flow Genkit (`bragGeneratorFlow`), 1 rota de API (`POST /api/brag`), 2 telas (dashboard e detalhe). O único teste (`app.spec.ts`) é o gerado pelo CLI e está desatualizado (ver doc 03). Os brags vivem só na memória do navegador.

Comece por [00-START-HERE.md](./00-START-HERE.md).

---

## Documentos deste projeto

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./00-START-HERE.md) | A pergunta da unidade, trilha, mapa do código e como rodar |
| [01-genkit-flows.md](./01-genkit-flows.md) | Genkit: plugin, `defineFlow`, schemas Zod com `.describe()`, `ai.generate` com saída estruturada, temperature e Developer UI |
| [02-api-de-ia-no-servidor-ssr.md](./02-api-de-ia-no-servidor-ssr.md) | Por que a IA mora no servidor; o `server.ts` do Angular SSR como back-end; Firebase AI Logic como alternativa |
| [03-front-consumindo-a-ia.md](./03-front-consumindo-a-ia.md) | `BragService` com signals, loading, mapeamento da resposta, detalhe com `computed` e o que se perde no F5 |
| [04-regras-do-agente-gemini-md.md](./04-regras-do-agente-gemini-md.md) | `GEMINI.md` como arquivo de regras do agente, o Angular CLI MCP e o código que desobedece às regras |
| [05-glossario.md](./05-glossario.md) | Termos novos do projeto |

## O que já está documentado antes (não repetido aqui)

| Documento | Conteúdo |
| --- | --- |
| [modulo02 / 02-structured-output.md](../../../modulo02-integracao-apis-llms/03-medical-appointment/docs/02-structured-output.md) | Structured output com Zod (em LangChain); aqui o mesmo conceito no Genkit |
| [modulo04 / 01-function-calling-e-design-de-tools.md](../../../modulo04-criacao-agentes-autonomos/02-function-calling-e-tool-use/docs/01-function-calling-e-design-de-tools.md) | "O schema é o prompt": as `.describe()` dos campos fazem esse papel aqui |
| [01 / 04-temperature-e-safety-settings.md](../../01-discovery-e-refinamento/docs/04-temperature-e-safety-settings.md) | Temperature: aqui ela é alta de propósito |
| [02 / 05-iterando-com-o-agente-no-editor.md](../../02-prototipacao-e-design-to-code/docs/05-iterando-com-o-agente-no-editor.md) | Angular CLI MCP |
| [modulo03 / 01-custom-agents-copilot.md](../../../modulo03-mcp-na-pratica/03-dev-instructions-agents/docs/01-custom-agents-copilot.md) | Instruções declarativas para agentes; o `GEMINI.md` é parente delas |

---

## Contexto do projeto

| Tecnologia | Papel neste projeto |
| --- | --- |
| Genkit (`genkit`, `@genkit-ai/google-genai`) | **Nova.** Framework do Google para flows de IA com schema, observabilidade e Developer UI |
| Gemini 2.5 Flash | **Novo** em código (no projeto 01 era só playground). Modelo do flow |
| Angular SSR (`@angular/ssr`) + Express 5 | **Nova.** Renderização no servidor; o mesmo Express serve a API de IA |
| Zod (via `genkit`) | Já existia (módulos 02–04); aqui define entrada e saída do flow |
| Tailwind CSS 4 | **Novo** no código. Estilo das telas (classes utilitárias) |
| Angular 21 + signals | Já existia (projetos 02–04) |
| `GEMINI.md` | **Novo.** Arquivo de regras para o agente de código |
| Angular CLI MCP | Já existia (projeto 02) |

### Contrato HTTP

| Rota | Corpo | Respostas |
| --- | --- | --- |
| `POST /api/brag` | `{ definition: string }` | 200 com `{ title, context, actionTaken, businessImpact, metrics[], technologiesUsed[], id }`; 400 sem `definition`; 500 se o flow falhar |

---

⬅️ Anterior: [04 · Glossário](../../04-testes-e2e-com-ia/docs/04-glossario.md) · **➡️ Próximo passo: [00 · Por onde começar](./00-START-HERE.md)**
