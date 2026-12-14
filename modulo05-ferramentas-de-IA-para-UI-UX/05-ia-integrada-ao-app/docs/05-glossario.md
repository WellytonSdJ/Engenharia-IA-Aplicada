# Glossário — 05-ia-integrada-ao-app

Termos já cobertos nos glossários dos projetos [01](../../01-discovery-e-refinamento/docs/06-glossario.md) (temperature, structured output), [02](../../02-prototipacao-e-design-to-code/docs/06-glossario.md) (signals, `input()`, Angular CLI MCP) e [03](../../03-agentes-de-codigo-com-openspec/docs/04-glossario.md) (`HttpClient`, reactive forms) não são repetidos aqui. Zod está no [glossário do módulo 02, projeto 03](../../../modulo02-integracao-apis-llms/03-medical-appointment/docs/05-glossario.md).

---

## Genkit

| Termo | Definição |
| --- | --- |
| **Genkit** | Framework open source do Google para lógica de IA em TypeScript/Go/Python: plugins, `generate`, flows e Developer UI. |
| **Plugin** | Pacote que conecta o Genkit a um provedor (`googleAI()` para o Gemini). |
| **`ai`** | Instância criada por `genkit({...})`; todas as chamadas passam por ela. |
| **Flow** | Função de IA registrada com `ai.defineFlow`, com schema de entrada e saída, observável. |
| **`inputSchema` / `outputSchema`** | Schemas Zod que definem o contrato do flow. |
| **`.describe()`** | Descrição de um campo Zod; vira instrução para o modelo sobre o que pôr ali. |
| **`ai.generate`** | Chamada ao modelo; com `output: { format: 'json', schema }` devolve objeto estruturado. |
| **Developer UI** | Interface local do Genkit (`genkit start`) para rodar flows e ver traces. |
| **Trace** | Registro de uma execução: prompt, config, tokens, tempo e resposta. |
| **`GEMINI_API_KEY`** | Variável de ambiente com a chave do Google AI Studio lida pelo plugin. |
| **Gemini 2.5 Flash** | Modelo rápido e barato do Gemini, usado no flow. |

---

## Arquitetura

| Termo | Definição |
| --- | --- |
| **SSR (Server-Side Rendering)** | Renderizar o HTML no servidor a cada requisição. |
| **`server.ts`** | Servidor Express do Angular SSR; aqui também hospeda a API de IA. |
| **`AngularNodeAppEngine`** | Motor que renderiza o app Angular dentro do Express. |
| **`RenderMode.Server`** | Modo de renderização por requisição, definido nas rotas de servidor. |
| **Hidratação** | O Angular no navegador "assume" o HTML vindo do servidor sem redesenhar. |
| **`withEventReplay`** | Reproduz eventos do usuário feitos antes de a hidratação terminar. |
| **`withFetch`** | Faz o `HttpClient` usar `fetch`, compatível com servidor e navegador. |
| **Firebase AI Logic** | SDKs para chamar o Gemini direto do cliente, com a chave protegida pelo Firebase. |
| **App Check** | Serviço do Firebase que atesta que a requisição vem do seu app legítimo. |
| **Brag document** | Registro das suas conquistas profissionais, com contexto, ação, impacto e métricas. |

---

## Front-end

| Termo | Definição |
| --- | --- |
| **`providedIn: 'root'`** | Service singleton para o app inteiro. |
| **`inject()`** | Obter uma dependência por função, sem construtor. |
| **`computed()`** | Signal derivado, recalculado quando os signals que lê mudam. |
| **`@empty`** | Bloco do `@for` exibido quando a lista está vazia. |
| **`effect()`** | Executa um efeito colateral quando signals mudam (ex.: salvar no `localStorage`). |
| **`isPlatformBrowser`** | Checagem para rodar código só no navegador, não no SSR. |
| **Tailwind CSS 4** | Framework de classes utilitárias; aqui via `@import "tailwindcss"` e PostCSS. |

---

## Agentes de código

| Termo | Definição |
| --- | --- |
| **Arquivo de contexto** | Arquivo do repositório que o agente carrega em toda sessão (`GEMINI.md`, `CLAUDE.md`, `AGENTS.md`). |
| **Gemini CLI** | Agente de código do Google para o terminal; lê o `GEMINI.md`. |
| **`OnPush`** | Estratégia de detecção de mudanças que só re-renderiza com input/signal novo. |
| **AXE** | Motor de checagem automática de acessibilidade. |

---

⬅️ Anterior: [04 · Regras do agente com GEMINI.md](./04-regras-do-agente-gemini-md.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: módulo 06, projeto 01, [Por onde começar](../../../modulo06-aiops-engenharia-agentica/01-fundamentos-e-iac-copilot/docs/00-START-HERE.md)**
