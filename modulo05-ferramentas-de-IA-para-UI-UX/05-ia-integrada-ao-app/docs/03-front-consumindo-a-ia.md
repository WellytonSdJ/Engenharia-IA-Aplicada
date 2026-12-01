# Front consumindo a IA — do clique ao card, sem travar a tela

> Este doc cobre o lado Angular do Brag-Bot: o service com signals, o dashboard e o detalhe. Antes, leia [02 · API no servidor](./02-api-de-ia-no-servidor-ssr.md). Signals e control flow já foram explicados no [projeto 02](../../02-prototipacao-e-design-to-code/docs/02-figma-para-codigo.md); aqui só o que é novo. Arquivos: [`brag.service.ts`](../src/app/services/brag.service.ts), [`dashboard.component.ts`](../src/app/dashboard/dashboard.component.ts), [`detail.component.ts`](../src/app/detail/detail.component.ts).
>
> **Em 30 segundos**
>
> - Um **service** `providedIn: 'root'` guarda o estado: `brags` (lista) e `loading`, ambos signals.
> - LLM demora **segundos**: o botão desabilita e mostra "Destilando..." enquanto `loading()` for `true`.
> - A resposta da API é **mapeada** para o tipo do front (`Brag`). Esse mapeamento é onde o contrato entre os dois lados fica frágil.
> - O detalhe usa `computed()` sobre o service. Como tudo vive em memória, um F5 apaga os brags.

---

## O que é

**Analogia: o painel de senhas da padaria.** Você faz o pedido (submit), o painel mostra "preparando" (loading) e, quando fica pronto, seu número aparece na lista (novo card). O painel é o **service**: todas as telas olham para ele.

```text
DashboardComponent ──onSubmit──► BragService.generateBrag(texto)
       ▲                              │ loading.set(true)
       │ lê brags() e loading()       │ POST /api/brag
       │                              ▼
       └──────────── brags.update([novo, ...antigos]); loading.set(false)

DetailComponent ──computed──► bragService.getBragById(id)
```

> ✅ **Checkpoint**: o estado da IA (lista e loading) mora num service compartilhado; os componentes só leem signals.

---

## Como está no projeto

### O service

```typescript
// src/app/services/brag.service.ts (trecho)
export interface Brag {
  id: string;
  title: string;
  context: string;
  impact: string;
  metrics: string;
  technologies: string[];
}

@Injectable({
  providedIn: 'root'
})
export class BragService {
  private http = inject(HttpClient);
  brags: WritableSignal<Brag[]> = signal([]);
  loading: WritableSignal<boolean> = signal(false);

  generateBrag(definition: string) {
    this.loading.set(true);

    this.http.post<any>('/api/brag', { definition }).subscribe({
      next: (res) => {
        const newBrag: Brag = {
          id: res.id || crypto.randomUUID(),
          title: res.title,
          context: res.context,
          impact: res.businessImpact || res.impact,
          metrics: Array.isArray(res.metrics) ? res.metrics.join(', ') : res.metrics,
          technologies: res.technologiesUsed || res.technologies || []
        };
        this.brags.update(current => [newBrag, ...current]);
        this.loading.set(false);
      },
```

| Linha-chave | Por quê |
| --- | --- |
| `providedIn: 'root'` | Uma instância para o app inteiro: dashboard e detalhe veem a mesma lista |
| `inject(HttpClient)` | Injeção por função em vez de construtor (estilo atual do Angular) |
| `brags.update(current => [newBrag, ...current])` | Imutável: cria um array novo, o signal notifica |
| `loading.set(false)` no `next` **e** no `error` | Sem isso, um erro deixaria o botão travado para sempre |

### O dashboard: loading e lista vazia

```html
<!-- src/app/dashboard/dashboard.component.ts (template, trecho) -->
          <button
            type="submit"
            [disabled]="!prompt.trim() || bragService.loading()"
            ...
          >
            @if(bragService.loading()) {
              <div class="w-5 h-5 border-2 border-slate-900/30 border-t-slate-900 rounded-full animate-spin"></div>
              <span>Destilando...</span>
            } @else {
              <span>Destilar Conquista</span>
```

```html
          @for (brag of bragService.brags(); track brag.id) {
            <a [routerLink]="['/detail', brag.id]" ...>
          } @empty {
            ...
              <p class="text-slate-400">Nenhum Brag Document gerado ainda.<br/>Descreva seu primeiro sucesso acima!</p>
          }
```

`@empty` é o bloco do `@for` para lista vazia: o **empty state** do [projeto 01](../../01-discovery-e-refinamento/docs/01-refinamento-de-requisitos-com-ia.md#os-3-estados-que-toda-tela-tem-e-todo-ticket-esquece) em uma linha.

### O detalhe: `computed` sobre o service

```typescript
// src/app/detail/detail.component.ts (trecho)
  // Gets the ID from the route params when it initializes
  id = this.route.snapshot.paramMap.get('id');

  // Computed signal based on the ID
  brag = computed(() => {
    if (!this.id) return undefined;
    return this.bragService.getBragById(this.id);
  });
```

`computed()` é um signal **derivado**: recalcula quando os signals que ele lê mudam (aqui, `brags()` dentro de `getBragById`). Se um brag chegasse enquanto você está no detalhe, a tela atualizaria sozinha.

> ✅ **Checkpoint**: `signal` guarda, `computed` deriva, `update` muda sem mutar. Loading volta a `false` nos dois caminhos.

---

## ⚠️ Pegadinhas

- **`post<any>` e o contrato que vaza.** O schema do servidor tem `actionTaken`; a interface `Brag` do front **não tem**. A "ação tomada", o campo mais importante de um brag, é descartada no mapeamento e nunca aparece na tela. Com `any`, o compilador não avisa. Tipar a resposta com o tipo do schema (`z.infer<typeof BragSchema>`) teria quebrado a compilação.
- **Mapeamento defensivo que esconde erro.** `res.businessImpact || res.impact` e `res.technologiesUsed || res.technologies || []` aceitam dois formatos "por via das dúvidas". Isso mascara mudança de contrato: se o servidor renomear um campo, o front segue mostrando vazio em vez de falhar.
- **F5 apaga tudo.** Os brags vivem num signal na memória do navegador. Recarregue o detalhe e o SSR renderiza "Conquista não encontrada": no servidor, o service está vazio; no cliente, também, porque a página recarregou.
- **Erro silencioso.** No `error`, o service só faz `console.error` e desliga o loading. O usuário clica, espera, e nada acontece. Falta um signal de erro e uma mensagem em `role="alert"` (como no [projeto 03](../../03-agentes-de-codigo-com-openspec/docs/03-feature-fullstack-guiada-por-spec.md)).
- **Teste que não testa o app.** O único spec, [`app.spec.ts`](../src/app/app.spec.ts), espera um `<h1>` com "Hello, brag-bot", que veio do template inicial do CLI e não existe mais. O teste de renderização falha.

---

## 🧪 Exercício

1. **Contrato único:** exporte `type BragResponse = z.infer<typeof BragSchema> & { id: string }` de um arquivo compartilhado, troque `post<any>` por `post<BragResponse>`, acrescente `actionTaken` ao `Brag` e mostre a seção "A ação" no detalhe.
2. **Persistência:** salve `brags()` no `localStorage` com um `effect()` e carregue no construtor do service. Cuidado: no servidor (SSR) não existe `localStorage`; use `isPlatformBrowser`.
3. **Erro visível:** crie `error = signal<string | null>(null)` e mostre a mensagem no dashboard.
4. Conserte o `app.spec.ts` para testar algo que existe (por exemplo, o `<main>` com `router-outlet`).

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Service com signals | [`brag.service.ts`](../src/app/services/brag.service.ts) | `providedIn: 'root'`, `loading`, `update` |
| Mapeamento frágil | [`brag.service.ts`](../src/app/services/brag.service.ts) | `post<any>`, `actionTaken` ausente |
| Loading no botão | [`dashboard.component.ts`](../src/app/dashboard/dashboard.component.ts) | `[disabled]`, `@if(bragService.loading())` |
| `@for` + `@empty` | [`dashboard.component.ts`](../src/app/dashboard/dashboard.component.ts) | Empty state |
| `computed` | [`detail.component.ts`](../src/app/detail/detail.component.ts) | `brag = computed(...)` |
| Rotas | [`app.routes.ts`](../src/app/app.routes.ts) | `detail/:id` |
| Teste desatualizado | [`app.spec.ts`](../src/app/app.spec.ts) | "Hello, brag-bot" |

---

⬅️ Anterior: [02 · API de IA no servidor (SSR)](./02-api-de-ia-no-servidor-ssr.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [04 · Regras do agente com GEMINI.md](./04-regras-do-agente-gemini-md.md)**
