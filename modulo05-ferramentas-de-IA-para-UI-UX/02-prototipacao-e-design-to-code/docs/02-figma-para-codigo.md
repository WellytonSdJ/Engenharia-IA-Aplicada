# Figma para código — print, specs e um prompt que proíbe improviso

> Este doc cobre o caminho "o designer já desenhou no Figma": a tela de extrato. Antes, leia [01 · Design tokens](./01-design-tokens-com-ia.md). Arquivos: [`imagem/extrato-pix.png`](../imagem/extrato-pix.png), [`briefing/figma-specs.txt`](../briefing/figma-specs.txt), [`prompts/figma-to-angular.md`](../prompts/figma-to-angular.md) e [`src/app/pix-history/`](../src/app/pix-history/pix-history.component.ts).
>
> **Em 30 segundos**
>
> - O modelo recebe **três** coisas: o print (visual), as specs do Dev Mode (medidas exatas) e o `styles.css` (tokens).
> - O print sozinho faz o modelo **chutar** medidas. As specs tiram o chute.
> - O prompt também fixa **como** o Angular deve ser escrito: standalone, signals, `@for`.
> - Este doc apresenta o Angular moderno que aparece em todos os projetos seguintes do módulo.

---

## O que é

**Handoff** é a passagem do design para o desenvolvimento. Tradicionalmente, o dev abre o Figma, mede tudo no olho e no **Dev Mode** (o painel que mostra padding, gap, fonte e cor de cada camada) e escreve o CSS. Com IA, você entrega essas mesmas fontes ao modelo.

**Analogia: o mestre de obras com a planta.** Mostrar só a foto de uma casa pronta e pedir "constrói igual" dá uma casa parecida. Entregar a foto **e** a planta com as cotas dá a casa certa. O print é a foto; o `figma-specs.txt` é a planta; o `styles.css` é o catálogo de materiais permitidos.

```text
extrato-pix.png ─────┐   (o que parece)
figma-specs.txt ─────┼─► prompt figma-to-angular ─► PixHistoryComponent (.ts .html .css)
src/styles.css ──────┘   (com o que pintar)
```

> ✅ **Checkpoint**: imagem diz *o que parece*; specs dizem *quanto mede*; tokens dizem *com o que pintar*.

---

## As specs do Dev Mode

```text
// briefing/figma-specs.txt (trecho)
Componente: TransactionItem
Layout: Auto Layout (Flexbox)
Direction: Horizontal
Justify Content: Space between
Align Items: Center
Padding: 16px 24px
Border-bottom: 1px solid #E2E8F0 (Usar token de borda)
```

O **Auto Layout** do Figma é, na prática, flexbox. Por isso a tradução é quase mecânica:

| Figma (Dev Mode) | CSS gerado em `pix-history.component.css` |
| --- | --- |
| Direction: Horizontal | `flex-direction: row` |
| Justify Content: Space between | `justify-content: space-between` |
| Padding: 16px 24px | `padding: var(--spacing-medium) var(--spacing-large)` |
| Border-bottom `#E2E8F0` "(usar token)" | `color-mix(in srgb, var(--color-text) 15%, transparent)` |
| Valor positivo `#10B981` | `color: var(--color-action)` |

Note a última linha: o Figma pedia verde `#10B981`, e o modelo trocou pelo token de ação (verde neon). É exatamente o que o prompt manda, mas é uma **decisão de design** que alguém precisa validar.

---

## O prompt

```markdown
<!-- prompts/figma-to-angular.md -->
1. **Arquitetura de Dados:** Crie um Standalone Component chamado `PixHistoryComponent`. Defina uma interface TypeScript para a transação (`id`, `title`, `amount`, `type`, `date`) e use um Signal com um array mockado de 3 transações para popular a tela.
2. **Control Flow Moderno:** No template HTML, você DEVE usar a sintaxe oficial `@for` do Angular 21 para iterar sobre o array de transações.
3. **Fidelidade e Tokens:** O layout deve espelhar a imagem do Figma, aplicando as regras de flexbox do arquivo de especificações. É ESTRITAMENTE PROIBIDO usar cores hexadecimais absolutas. Leia o @src/styles.css e consuma as nossas variáveis nativas.
4. **Ícones:** Use a biblioteca oficial do @material-symbols-outlined para representar setas de envio/recebimento.
```

Duas coisas para reparar:

- O prompt fixa **a versão e o estilo** do framework. Sem isso, o modelo mistura Angular de 2018 (`*ngFor`, `NgModule`) com o de hoje, porque viu muito mais código antigo.
- O pedido ao agente ([`componente-figma.txt`](../prompts/componente-figma.txt)) é curto e **referencia** o prompt de sistema e os arquivos com `@`: "Atuando com base no arquivo @prompts/figma-to-angular.md, analise a imagem em anexo e leia as regras estruturais do @figma-specs.txt."

---

## Como está no projeto: Angular moderno em 1 componente

```typescript
// src/app/pix-history/pix-history.component.ts
export interface Transaction {
  id: string;
  title: string;
  amount: number;
  type: 'received' | 'sent';
  date: string;
}

@Component({
  selector: 'app-pix-history',
  standalone: true,
  imports: [CurrencyPipe, DatePipe],
  templateUrl: './pix-history.component.html',
  styleUrl: './pix-history.component.css'
})
export class PixHistoryComponent {
  transactions = signal<Transaction[]>([
    { id: '1', title: 'Transferência Recebida', amount: 150.00, type: 'received', date: '2023-10-27T10:00:00Z' },
    // ...
  ]);
}
```

```html
<!-- src/app/pix-history/pix-history.component.html (trecho) -->
@for (transaction of transactions(); track transaction.id) {
  <div class="transaction-item">
    ...
    <span class="transaction-amount" [class.amount-received]="transaction.type === 'received'" [class.amount-sent]="transaction.type === 'sent'">
      {{ transaction.type === 'received' ? '+' : '-' }} {{ transaction.amount | currency:'BRL' }}
    </span>
  </div>
}
```

Para quem vem do React, o mapa mental:

| Angular 21 | Equivalente aproximado em React | O que é |
| --- | --- | --- |
| **Standalone component** (`imports: [...]` no próprio componente) | Componente que importa o que usa | Sem `NgModule` central; cada componente declara suas dependências |
| `signal([...])` | `useState` | Estado reativo. Lê com `transactions()`, escreve com `.set()`/`.update()` |
| `@for (x of lista(); track x.id)` | `lista.map(x => <... key={x.id}/>)` | Loop no template; `track` é a `key` |
| `@if (cond) { } @else { }` | `{cond ? ... : ...}` | Condicional no template |
| `[class.x]="cond"` | `className={cond ? 'x' : ''}` | Liga uma classe a uma condição |
| `\| currency:'BRL'` | `Intl.NumberFormat(...)` | **Pipe**: transforma o valor só para exibir |
| `loadComponent: () => import(...)` | `React.lazy(() => import(...))` | Rota que carrega o componente sob demanda |

> ✅ **Checkpoint**: standalone + signal + `@for`/`@if` é o "Angular moderno". Se a IA te devolver `*ngFor` ou `NgModule`, ela está escrevendo Angular antigo: corrija o prompt.

### Responsividade

```css
/* src/app/pix-history/pix-history.component.css */
@media (max-width: 600px) {
    .transaction-item {
        flex-direction: column;
        align-items: flex-start;
    }
```

Esse trecho não veio do Figma (que só tinha a versão desktop): veio de um pedido de correção posterior, visto no [doc 05](./05-iterando-com-o-agente-no-editor.md).

---

## ⚠️ Pegadinhas

- **Só o print.** Sem as specs, o modelo estima `padding: 15px` onde era 16, e `font-weight: 500` onde era 600. Pequeno em uma tela, enorme em vinte.
- **Spec com hex "para usar token".** O `figma-specs.txt` diz `#E2E8F0 (Usar token de borda)`, mas esse token não existe no `styles.css`. O modelo improvisou com `color-mix`. Funciona, mas o certo é o design system ganhar o token (ou o designer usar um que existe).
- **Mock que vira produção.** O signal com 3 transações fixas é ótimo para validar o visual. Para dado real, ele precisa vir de um service HTTP (como no [projeto 03](../../03-agentes-de-codigo-com-openspec/docs/03-feature-fullstack-guiada-por-spec.md)).
- **Lógica no template.** `transaction.type === 'received' ? '+' : '-'` repetido em três lugares. Um `computed()` ou um campo derivado deixaria o template mais limpo.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Print de referência | [`imagem/extrato-pix.png`](../imagem/extrato-pix.png) | O visual que o modelo recebeu |
| Specs do Dev Mode | [`briefing/figma-specs.txt`](../briefing/figma-specs.txt) | Auto Layout = flexbox |
| Prompt de sistema | [`prompts/figma-to-angular.md`](../prompts/figma-to-angular.md) | Standalone, signal, `@for`, proibição de hex |
| Pedido ao agente | [`prompts/componente-figma.txt`](../prompts/componente-figma.txt) | Referências com `@` |
| Componente | [`pix-history.component.ts`](../src/app/pix-history/pix-history.component.ts) | `Transaction`, `signal` |
| Template | [`pix-history.component.html`](../src/app/pix-history/pix-history.component.html) | `@for ... track`, `[class.x]`, pipes |

---

⬅️ Anterior: [01 · Design tokens com IA](./01-design-tokens-com-ia.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [03 · Stitch e refatoração](./03-stitch-e-refatoracao.md)**
