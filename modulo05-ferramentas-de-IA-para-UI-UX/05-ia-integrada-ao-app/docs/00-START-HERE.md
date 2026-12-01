# Por onde começar

Quinto e último projeto do módulo 05. Os projetos [01](../../01-discovery-e-refinamento/docs/00-START-HERE.md) a [04](../../04-testes-e2e-com-ia/docs/00-START-HERE.md) usaram a IA **para construir** software. Este usa a IA **dentro** do software: o usuário final aperta um botão e um LLM trabalha para ele.

---

## O que estamos construindo e por quê

**Brag document** é aquele documento em que você anota suas conquistas no trabalho, para não chegar na avaliação de desempenho com "hmm, acho que fiz umas coisas". O problema: ninguém escreve bem sobre si mesmo às 18h de uma sexta. O Brag-Bot recebe o rascunho informal e devolve a versão executiva.

```text
entrada:  "Eu otimizei a API ontem e ficou 10x mais rápida porque coloquei redis, a diretoria gostou..."
saída:    título · contexto · ação tomada · impacto de negócio · métricas · tecnologias
```

A pergunta desta unidade:

> **"Como colocar uma chamada de LLM dentro do app sem expor a chave, sem receber texto solto e sem travar a tela?"**

| Problema | Resposta do projeto | Doc |
| --- | --- | --- |
| Texto solto é difícil de exibir | Flow do **Genkit** com schema Zod de saída | [01](./01-genkit-flows.md) |
| Chave de API no navegador é chave vazada | Chamada no **servidor** (`server.ts` do SSR) | [02](./02-api-de-ia-no-servidor-ssr.md) |
| LLM demora segundos | Signal de **loading** + botão desabilitado | [03](./03-front-consumindo-a-ia.md) |
| Agente gerando Angular desatualizado | **`GEMINI.md`** + Angular CLI MCP | [04](./04-regras-do-agente-gemini-md.md) |

---

## Trilha de leitura

| # | Documento | Por que ler |
| --- | --- | --- |
| 0 | [Structured output no módulo 02](../../../modulo02-integracao-apis-llms/03-medical-appointment/docs/02-structured-output.md) e trilha do [projeto 02](../../02-prototipacao-e-design-to-code/docs/00-START-HERE.md#trilha-de-leitura) | Zod como contrato e Angular moderno |
| 1 | [01-genkit-flows.md](./01-genkit-flows.md) | O coração do app: a chamada ao modelo com schema |
| 2 | [02-api-de-ia-no-servidor-ssr.md](./02-api-de-ia-no-servidor-ssr.md) | Onde essa chamada mora e por quê |
| 3 | [03-front-consumindo-a-ia.md](./03-front-consumindo-a-ia.md) | Do clique ao card na tela |
| 4 | [04-regras-do-agente-gemini-md.md](./04-regras-do-agente-gemini-md.md) | Como o agente que escreveu o app foi instruído (e onde ele desobedeceu) |
| 5 | [05-glossario.md](./05-glossario.md) | Consulta rápida |

---

## Mapa do código

| Arquivo | Doc | O que faz |
| --- | --- | --- |
| [`src/flows.ts`](../src/flows.ts) | 01 | `genkit()`, `BragInputSchema`, `BragSchema`, `bragGeneratorFlow` |
| [`src/server.ts`](../src/server.ts) | 02 | Express: `POST /api/brag`, estáticos e render SSR |
| [`src/main.server.ts`](../src/main.server.ts), [`src/app/app.config.server.ts`](../src/app/app.config.server.ts), [`src/app/app.routes.server.ts`](../src/app/app.routes.server.ts) | 02 | Bootstrap e rotas do lado servidor (`RenderMode.Server`) |
| [`src/app/app.config.ts`](../src/app/app.config.ts) | 02, 03 | `provideHttpClient(withFetch())`, hidratação |
| [`src/app/services/brag.service.ts`](../src/app/services/brag.service.ts) | 03 | Estado (`brags`, `loading`) e chamada à API |
| [`src/app/dashboard/dashboard.component.ts`](../src/app/dashboard/dashboard.component.ts) | 03 | Formulário + lista com `@for`/`@empty` |
| [`src/app/detail/detail.component.ts`](../src/app/detail/detail.component.ts) | 03 | Detalhe por id com `computed` |
| [`src/app/app.routes.ts`](../src/app/app.routes.ts) | 03 | `''` e `detail/:id`, lazy |
| [`.gemini/GEMINI.md`](../.gemini/GEMINI.md) | 04 | Regras para o agente |
| [`.vscode/mcp.json`](../.vscode/mcp.json) | 04 | Angular CLI MCP |
| [`package.json`](../package.json) | 01 | Script `genkit:ui` |

---

## O fluxo em uma linha

```text
textarea ─► BragService.generateBrag ─► loading=true ─► POST /api/brag
  ─► server.ts valida definition ─► bragGeneratorFlow ─► ai.generate({ schema: BragSchema })
  ─► JSON + id ─► service mapeia p/ Brag ─► brags.update([novo, ...]) ─► card na lista
```

---

## Como rodar e ver o que importa

```bash
npm install
export GEMINI_API_KEY="sua-chave"     # PowerShell: $env:GEMINI_API_KEY="sua-chave"
npm start                             # http://localhost:4200
```

1. Digite um rascunho bem informal e clique em **Destilar Conquista**: o botão vira "Destilando..." e, segundos depois, aparece um card.
2. Clique no card: o detalhe mostra contexto, impacto e métricas.
3. Aperte **F5** no detalhe: "Conquista não encontrada" (doc 03).
4. Rode `npm run genkit:ui`, abra a Developer UI, escolha `bragGeneratorFlow` e rode o mesmo rascunho: veja o JSON cru e o trace da chamada (doc 01).

---

## 🧪 Exercícios

| Exercício | Onde |
| --- | --- |
| Testar temperatures diferentes no flow | [01 · Genkit flows](./01-genkit-flows.md#-exercício) |
| Desenhar a versão com Firebase AI Logic | [02 · API no servidor](./02-api-de-ia-no-servidor-ssr.md#-exercício) |
| Persistir os brags e tipar a resposta | [03 · Front](./03-front-consumindo-a-ia.md#-exercício) |
| Alinhar o código às regras do `GEMINI.md` | [04 · GEMINI.md](./04-regras-do-agente-gemini-md.md#-exercício) |

---

⬅️ Anterior: [Documentação](./README.md) · **➡️ Próximo passo: [01 · Genkit flows](./01-genkit-flows.md)**
