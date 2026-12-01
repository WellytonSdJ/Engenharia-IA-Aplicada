# Stitch e refatoração — quando a IA desenha e você arruma a casa

> Este doc cobre o caminho "ainda não tem design": a tela de comprovante, desenhada pelo **Google Stitch** e refatorada para o nosso padrão. Antes, leia [02 · Figma para código](./02-figma-para-codigo.md). Arquivos: [`briefing/google-stitch.txt`](../briefing/google-stitch.txt), [`stitch/comprovante_stitch.html`](../stitch/comprovante_stitch.html), [`prompts/stitch-code-refactor.md`](../prompts/stitch-code-refactor.md) e [`src/app/pix-receipt/`](../src/app/pix-receipt/pix-receipt.ts).
>
> **Em 30 segundos**
>
> - **Stitch** é uma ferramenta do Google que gera **telas** (visual + HTML/Tailwind) a partir de um prompt.
> - O código que sai é um **protótipo**: paleta própria, valores fixos, Tailwind via CDN, header e avatar que ninguém pediu.
> - O segundo passo é um prompt de **refatoração**: vira componente standalone, com `input()` e consumindo os tokens.
> - Regra de ouro: código gerado por ferramenta de protótipo é **matéria-prima**, nunca vai direto para `src/`.

---

## O que é

Duas ferramentas, dois papéis:

| | Figma + agente ([doc 02](./02-figma-para-codigo.md)) | Stitch + agente (este doc) |
| --- | --- | --- |
| Quem desenha | Designer | IA |
| Entrada | Print + specs | Um parágrafo de texto |
| Bom para | Tela com design aprovado | Explorar ideias, telas sem designer |
| Saída | Componente direto | HTML bruto → refatoração |

**Analogia: a maquete e a obra.** O Stitch faz a maquete: em minutos você vê a ideia, mostra para o time, muda. Mas ninguém mora numa maquete. A refatoração é a obra: mesma forma, com os materiais e normas da casa (tokens, componentes, Angular).

```text
"crie um comprovante Pix..." ─► [Stitch] ─► comprovante_stitch.html (Tailwind, paleta própria)
                                                    │
                     prompt stitch-code-refactor ───┤  + src/styles.css
                                                    ▼
                                   PixReceiptComponent (.ts .html .css, só tokens)
```

> ✅ **Checkpoint**: Stitch gera **protótipo**. O componente nasce da **refatoração** desse protótipo.

---

## O prompt do Stitch

```text
// briefing/google-stitch.txt
Crie uma tela web desktop para um 'Comprovante de Transferência Pix' de sucesso. O design deve ser moderno, clean e minimalista, pensado para monitores largos. O conteúdo deve estar em um card centralizado com sombra suave. Preciso dos seguintes elementos dentro do card: um ícone grande de 'check' de sucesso no topo, o valor R$ 150,00 em destaque, o nome do recebedor 'Ana S.', a data e hora, e um botão largo no rodapé escrito 'Voltar ao Início'. Use tons de azul escuro e verde neon para os destaques.
```

Bom prompt de tela: plataforma (web desktop), estilo, layout (card centralizado), **lista de elementos** e direção de cor.

## O que o Stitch devolveu

```html
<!-- stitch/comprovante_stitch.html (trechos) -->
<script src="https://cdn.tailwindcss.com?plugins=forms,container-queries"></script>
...
colors: {
    "primary": "#0f49bd",
    "accent": "#39ff14", // Neon Green
    ...
},
fontFamily: { "display": ["Space Grotesk"] },
...
<p class="text-5xl font-bold text-white mb-8 tracking-tighter">R$ 150,00</p>
```

| Problema do protótipo | Por que não serve como está |
| --- | --- |
| Paleta própria (`#0f49bd`, `#39ff14`) e fonte Space Grotesk | Não é a nossa marca (`#0A192F`, `#64FFDA`, Montserrat/Inter) |
| Tailwind via CDN, configurado num `<script>` | O projeto não usa Tailwind |
| Header com logo, navegação, notificações e avatar | Ninguém pediu; o app já tem menu lateral |
| `R$ 150,00` e `Ana S.` escritos no HTML | Dado fixo: o comprovante precisa receber dados |
| Imagem de avatar apontando para uma URL externa | Dependência solta |

---

## Como está no projeto: a refatoração

```markdown
<!-- prompts/stitch-code-refactor.md -->
1. **Componentização Angular 21:** Crie um Standalone Component chamado `PixReceiptComponent`. Use `@Input` Signals para receber os dados dinâmicos (valor, nome).
2. **Estilização Restrita (Design Tokens):** Você está PROIBIDO de usar cores hexadecimais absolutas. Leia o @src/styles.css e substitua os estilos do Stitch por nossas variáveis nativas (ex: `var(--color-primary)`).
3. **Layout Desktop:** Mantenha o card centralizado na tela web.
```

O resultado:

```typescript
// src/app/pix-receipt/pix-receipt.ts
@Component({
  selector: 'app-pix-receipt',
  standalone: true,
  imports: [CurrencyPipe],
  templateUrl: './pix-receipt.html',
  styleUrl: './pix-receipt.css'
})
export class PixReceiptComponent {
  nome = input.required<string>();
  valor = input.required<number>();
}
```

```html
<!-- src/app/pix-receipt/pix-receipt.html (trecho) -->
<p class="receipt-amount">{{ valor() | currency:'BRL':'symbol':'1.2-2' }}</p>
...
<span class="detail-value highlight">{{ nome() }}</span>
```

| Stitch | Componente | O que mudou |
| --- | --- | --- |
| `R$ 150,00` fixo | `valor = input.required<number>()` + `currency` pipe | Dado vem de fora, formatação pelo Angular |
| `Ana S.` fixo | `nome = input.required<string>()` | Idem |
| `class="text-accent text-6xl"` | `.check-icon { color: var(--color-action); }` | Tailwind → CSS do componente com tokens |
| Header inteiro | removido | Fora do escopo do componente |

### `input()`: a versão signal do `@Input`

```typescript
nome = input.required<string>();   // signal de entrada; lê com nome()
```

O prompt fala em "`@Input` Signals", e o modelo usou a API moderna `input()`, que é exatamente isso: uma entrada de componente que se comporta como signal (lê com `()`, dá para usar em `computed()`). O `.required` faz o template de quem usa o componente **não compilar** se esquecer de passar o valor.

> ✅ **Checkpoint**: refatorar = trocar valor fixo por `input()`, trocar classe utilitária por token, e cortar o que não é do componente.

---

## ⚠️ Pegadinhas

- **Dados fixos que sobraram.** Data (`24 de Maio, 2024`), hora, instituição (`Banco Neon`) e ID da transação continuam **escritos no HTML** do componente. O prompt só mencionou valor e nome, e o modelo fez exatamente isso. Liste **todos** os campos dinâmicos no prompt.
- **Botões que não fazem nada.** "Voltar ao Início", "Compartilhar", "Baixar PDF" vieram do Stitch e não têm `(click)`. Parecem prontos, mas são cenário.
- **Cores do protótipo disfarçadas.** O CSS do comprovante tem `rgba(10, 25, 47, ...)` e `rgba(100, 255, 218, ...)`: tokens reescritos em RGB (ver [doc 01](./01-design-tokens-com-ia.md#️-pegadinhas)).
- **`<main>` dentro de `<main>`.** O componente usa `<main class="receipt-container">` e é renderizado dentro do `<main>` do `app.html`. A página só deve ter um `<main>`: troque por `<section>` ou `<div>`.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Prompt de tela | [`briefing/google-stitch.txt`](../briefing/google-stitch.txt) | Elementos listados, direção de cor |
| Protótipo | [`stitch/comprovante_stitch.html`](../stitch/comprovante_stitch.html) | Paleta própria, Tailwind CDN, dados fixos |
| Prompt de refatoração | [`prompts/stitch-code-refactor.md`](../prompts/stitch-code-refactor.md) | Componente, `input`, proibição de hex |
| Pedido ao agente | [`prompts/refatoracao-stich.txt`](../prompts/refatoracao-stich.txt) | Referencia o prompt e os arquivos com `@` |
| Componente | [`pix-receipt.ts`](../src/app/pix-receipt/pix-receipt.ts) | `input.required()` |
| Template | [`pix-receipt.html`](../src/app/pix-receipt/pix-receipt.html) | `currency` pipe, dados que ficaram fixos |

---

⬅️ Anterior: [02 · Figma para código](./02-figma-para-codigo.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [04 · Componentes acessíveis com IA](./04-componentes-acessiveis-com-ia.md)**
