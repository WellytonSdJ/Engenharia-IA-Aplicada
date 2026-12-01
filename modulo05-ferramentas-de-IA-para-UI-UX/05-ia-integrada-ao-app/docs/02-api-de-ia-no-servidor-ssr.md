# API de IA no servidor (SSR) — a chave fica na cozinha

> Este doc cobre **onde** a chamada ao modelo mora: no Express que o Angular SSR já traz. Antes, leia [01 · Genkit flows](./01-genkit-flows.md). Arquivos: [`src/server.ts`](../src/server.ts), [`src/app/app.config.server.ts`](../src/app/app.config.server.ts) e [`src/app/app.routes.server.ts`](../src/app/app.routes.server.ts).
>
> **Em 30 segundos**
>
> - Chamar o Gemini **do navegador** exige a chave no navegador, e qualquer um a copia do DevTools.
> - O Angular com **SSR** já tem um servidor Express (`server.ts`). Ganhamos um back-end "de graça" e colocamos ali `POST /api/brag`.
> - A rota valida a entrada, chama o flow e traduz falha em 400/500.
> - A alternativa sem back-end próprio é chamar o modelo do cliente com **Firebase AI Logic**, que protege a chave do lado do Google.

---

## O que é

**Analogia: restaurante com cozinha fechada.** O cliente (navegador) faz o pedido no balcão (`POST /api/brag`). A receita secreta e a despensa (chave de API, prompt, modelo) ficam na cozinha (servidor). Ninguém no salão vê a receita, e a cozinha pode recusar pedido malfeito.

```text
navegador                          servidor (Node, mesmo processo do SSR)
─────────                          ───────────────────────────────────────
POST /api/brag {definition} ─────► express.json() ─► valida ─► bragGeneratorFlow ─► Gemini
                            ◄───── 200 JSON | 400 | 500        (GEMINI_API_KEY só existe aqui)
GET /detail/abc ─────────────────► AngularNodeAppEngine ─► HTML renderizado no servidor
```

| Chamar do navegador (chave exposta) | Chamar do servidor (aqui) |
| --- | --- |
| Chave no bundle JS ou na requisição | Chave numa variável de ambiente do servidor |
| Prompt visível e alterável pelo usuário | Prompt no código do servidor |
| Sem limite de uso por usuário | Dá para pôr auth e rate limit na rota |
| Zero infraestrutura | Precisa de um servidor (o SSR já tem) |

> ✅ **Checkpoint**: chave de LLM nunca vai para o navegador. Ou ela fica num servidor seu, ou num serviço que a protege por você.

---

## Como está no projeto

### O Express do SSR ganhou uma rota

```typescript
// src/server.ts (trecho)
const app = express();
app.use(express.json());
const angularApp = new AngularNodeAppEngine();
...
/**
 * API route for generating brags using Genkit flow
 */
app.post('/api/brag', async (req, res) => {
  try {
    const { definition } = req.body;
    if (!definition) {
      res.status(400).json({ error: 'Definition is required' });
      return;
    }
    const result = await bragGeneratorFlow({ definition });
    res.json(result);
  } catch (error) {
    console.error('Error generating brag:', error);
    res.status(500).json({ error: 'Failed to generate brag' });
  }
});

/**
 * Handle all other requests by rendering the Angular application.
 */
app.use((req, res, next) => {
  angularApp
    .handle(req)
```

A **ordem** importa: `express.json()`, depois os estáticos, depois `/api/brag`, e por último o "pega-tudo" que renderiza o Angular. Se o pega-tudo viesse antes, `/api/brag` devolveria HTML.

O mesmo arquivo exporta `reqHandler`, que é o que o dev server (`ng serve`) usa. Por isso `npm start` já atende `/api/brag` sem você subir outro processo.

### SSR em três arquivos

| Arquivo | Papel |
| --- | --- |
| [`main.server.ts`](../src/main.server.ts) | Bootstrap do app no servidor |
| [`app.config.server.ts`](../src/app/app.config.server.ts) | `provideServerRendering(withRoutes(serverRoutes))`, mesclado com o config do cliente |
| [`app.routes.server.ts`](../src/app/app.routes.server.ts) | `path: '**'` → `RenderMode.Server`: toda rota é renderizada a cada requisição |

E no cliente:

```typescript
// src/app/app.config.ts (trecho)
    provideRouter(routes), provideClientHydration(withEventReplay()),
    provideHttpClient(withFetch())
```

**Hidratação**: o navegador recebe o HTML pronto e o Angular "assume" a página sem redesenhar. `withEventReplay()` guarda cliques feitos antes de o JS carregar e os reproduz depois. `withFetch()` faz o `HttpClient` usar `fetch`, que funciona igual no servidor e no navegador.

> ✅ **Checkpoint**: SSR deu ao app um servidor Node. A API de IA mora nele, ao lado da renderização.

---

## O desenho ideal × o que foi feito: Firebase AI Logic

A proposta da unidade era integrar IA "sem gerenciar infraestrutura", e o caminho apontado para isso é o **Firebase AI Logic**: SDKs que deixam o app (web ou mobile) chamar o Gemini **direto do cliente**, com o Firebase no meio guardando a chave e o **App Check** verificando que a chamada vem do seu app de verdade.

| | Genkit no servidor (feito) | Firebase AI Logic no cliente (proposta) |
| --- | --- | --- |
| Onde roda o prompt | No seu servidor | No cliente (com a chave protegida pelo Firebase) |
| Infra sua | Um servidor Node (o SSR) | Nenhuma além do projeto Firebase |
| Proteção contra abuso | Você implementa (auth, rate limit) | App Check + cotas do Firebase |
| Prompt escondido | Sim | Não: o prompt está no bundle |
| Lógica complexa (vários passos, tools, RAG) | Natural (flows) | Limitada ao cliente |

O projeto foi pelo Genkit: mais controle, o prompt fica escondido e o SSR já pagava o servidor. Para um app sem servidor, que só precisa de uma chamada simples, o AI Logic é o atalho.

---

## ⚠️ Pegadinhas

- **Sem limite de tamanho nem de taxa.** `definition` pode ter 1 MB e ser enviada mil vezes por minuto, e cada chamada custa. Limite o tamanho (Zod no corpo, como no [módulo 04](../../../modulo04-criacao-agentes-autonomos/02-function-calling-e-tool-use/docs/04-api-chat-http.md)) e ponha rate limit ([módulo 03](../../../modulo03-mcp-na-pratica/07-api-security-auth-rate-limiting/customers-mcp/docs/03-rate-limiting.md)).
- **Validação manual e rasa.** `if (!definition)` aceita `definition: 123` ou `{}`. O flow já tem `BragInputSchema`: use `BragInputSchema.safeParse(req.body)` na rota e devolva 400 com o motivo.
- **Todo erro vira 500.** Chave inválida, cota estourada e modelo fora do ar viram a mesma mensagem. Para o usuário tudo bem; para você, logue a causa (o `console.error` já faz isso) e diferencie 503 de 500 se for tratar no front.
- **Achar que SSR = segurança.** O SSR renderiza HTML; quem protege a chave é ela estar **só** no código de servidor (`flows.ts`, importado só pelo `server.ts`). Se um componente importar `flows.ts`, o bundle do navegador tenta levar o Genkit junto.

---

## 🧪 Exercício

Desenhe (ou implemente) a versão Firebase AI Logic do Brag-Bot:

1. Que partes do `server.ts` somem?
2. Para onde vai o prompt e o schema? Que risco isso traz?
3. Que configuração de App Check você precisaria para que só o seu domínio chame o modelo?

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Rota de IA | [`src/server.ts`](../src/server.ts) | `app.post('/api/brag')`, 400/500 |
| Ordem dos middlewares | [`src/server.ts`](../src/server.ts) | JSON → estáticos → API → render |
| `reqHandler` | [`src/server.ts`](../src/server.ts) | Usado pelo dev server |
| Config de servidor | [`src/app/app.config.server.ts`](../src/app/app.config.server.ts) | `provideServerRendering` |
| Modo de renderização | [`src/app/app.routes.server.ts`](../src/app/app.routes.server.ts) | `RenderMode.Server` |
| Hidratação e fetch | [`src/app/app.config.ts`](../src/app/app.config.ts) | `withEventReplay`, `withFetch` |
| SSR no build | [`angular.json`](../angular.json) | `outputMode: "server"`, `ssr.entry` |

---

⬅️ Anterior: [01 · Genkit flows](./01-genkit-flows.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [03 · Front consumindo a IA](./03-front-consumindo-a-ia.md)**
