# Componentes acessíveis com IA — acessibilidade como requisito do prompt

> Este doc cobre o modal de erro gerado com um prompt de acessibilidade e a correção de contraste. Antes, leia [01 · Design tokens](./01-design-tokens-com-ia.md). Arquivos: [`prompts/a11y-component-generator.md`](../prompts/a11y-component-generator.md) e [`src/app/components/error-modal/`](../src/app/components/error-modal/error-modal.ts).
>
> **Em 30 segundos**
>
> - **A11y** (acessibilidade) = a tela funciona para quem usa leitor de tela, só teclado ou tem baixa visão.
> - Se o prompt não pede, a IA gera um `<div>` bonito e mudo. O prompt de a11y exige **ARIA**, **teclado** e **tokens**.
> - O modal do projeto mostra o básico bem feito: `role="alertdialog"`, `aria-modal`, foco inicial no botão, ESC fecha.
> - **Contraste** é a pegadinha mais comum, e a mais fácil de medir.

---

## O que é

Um modal "comum" é só um `div` por cima da página. Para quem enxerga e usa mouse, ótimo. Para quem usa leitor de tela, ele **não existe**: o leitor continua lendo a página de trás e não avisa que um erro apareceu.

**Analogia: a rampa do prédio.** Construir a rampa junto com a escada custa quase nada. Quebrar a calçada depois para pôr rampa custa caro. Pôr acessibilidade no **prompt** é construir a rampa junto: o componente já nasce certo.

| O que o usuário precisa | Como o código atende | WCAG/ARIA |
| --- | --- | --- |
| Saber que **é um alerta** e que o resto da página está bloqueado | `role="alertdialog"` + `aria-modal="true"` | Papel e modalidade |
| Ouvir **título e mensagem** quando abre | `aria-labelledby` + `aria-describedby` apontando para os `id`s | Nome e descrição acessíveis |
| Não ficar perdido com o teclado | Foco vai para o botão Fechar ao abrir | Gerenciamento de foco |
| Fechar sem mouse | Tecla ESC | Operável por teclado |
| Botão com ícone "×" fazer sentido | `aria-label="Fechar"` + `aria-hidden` no "×" | Nome acessível |

> ✅ **Checkpoint**: acessível = **anunciado** (ARIA), **operável** (teclado/foco) e **legível** (contraste).

---

## O prompt

```markdown
<!-- prompts/a11y-component-generator.md -->
1. **Acessibilidade Universal:** O template HTML DEVE conter as marcações WAI-ARIA corretas de acordo com o tipo de componente (`aria-label`, `aria-hidden`, `role`, `aria-modal`, etc).
2. **Navegação:** Deve suportar navegação nativa por teclado (gerenciamento de foco e tecla ESC quando aplicável).
3. **Estilização Restrita:** O arquivo `.css` do componente NÃO DEVE conter nenhuma cor ou espaçamento em valor absoluto (ex: `#FFF` ou `16px`). Ele deve OBRIGATORIAMENTE consumir as variáveis globais do sistema usando a sintaxe `var(--nome-da-variavel)`.
```

É um prompt **genérico** ("de acordo com o tipo de componente"): serve para modal, menu, tabs... Você o reutiliza e muda só o pedido.

---

## Como está no projeto

```html
<!-- src/app/components/error-modal/error-modal.html -->
<div class="modal-backdrop" (click)="close.emit()"></div>
<div class="modal-dialog" role="alertdialog" aria-modal="true" aria-labelledby="error-modal-title"
    aria-describedby="error-modal-message">
    <div class="modal-header">
        <h2 id="error-modal-title" class="modal-title">{{ title() }}</h2>
        <button #closeBtn class="close-button" aria-label="Fechar" (click)="close.emit()">
            <span aria-hidden="true">&times;</span>
        </button>
    </div>
```

```typescript
// src/app/components/error-modal/error-modal.ts
export class ErrorModal implements AfterViewInit {
  // Estado recebido via Signals
  title = input.required<string>();
  message = input.required<string>();

  // Ação de fechamento
  close = output<void>();

  @ViewChild('closeBtn') closeBtn?: ElementRef<HTMLButtonElement>;

  // A11y: Fechamento com tecla ESC
  @HostListener('document:keydown.escape')
  onEscape() {
    this.close.emit();
  }

  // A11y: Trap e gerenciamento de foco inicial
  ngAfterViewInit() {
    this.closeBtn?.nativeElement.focus();
  }
}
```

| Peça | O que faz |
| --- | --- |
| `output<void>()` | Evento de saída: o pai escuta com `(close)="..."`. Versão moderna do `@Output() EventEmitter` |
| `@HostListener('document:keydown.escape')` | Escuta ESC na página inteira |
| `ngAfterViewInit` + `focus()` | Assim que o modal aparece, o foco vai para o botão Fechar |

E quem usa o modal ([`pix-transfer.html`](../src/app/pix-transfer/pix-transfer.html)) só passa texto e escuta o fechamento:

```html
<!-- src/app/pix-transfer/pix-transfer.html -->
@if (showErrorModal()) {
<app-error-modal title="Limite Excedido"
    message="Para sua segurança, transferências Pix acima de R$ 5.000,00 precisam ser aprovadas pelo seu gerente."
    (close)="showErrorModal.set(false)"></app-error-modal>
}
```

A mensagem segue o estilo do [UX writing do projeto 01](../../01-discovery-e-refinamento/docs/03-ux-writing-com-ia.md): não culpa o usuário e explica o motivo.

---

## Contraste: a pegadinha mais comum

**Contraste** é a diferença de luminosidade entre texto e fundo. A WCAG nível AA pede razão de pelo menos **4,5:1** para texto normal. Dá para medir no DevTools (inspecionar o texto → seletor de cor mostra a razão).

O [`correcao_css.md`](../prompts/correcao_css.md) registra um pedido de correção desse tipo: "o texto está com uma cor escura sobre o fundo azul noturno", pedindo para aplicar `var(--color-text-light)`.

---

## ⚠️ Pegadinhas

- **O comentário diz "trap", o código não faz trap.** O `ngAfterViewInit` só põe o foco inicial. Um **focus trap** de verdade impede que o Tab saia do modal para a página de trás. Hoje, apertando Tab algumas vezes, o foco escapa.
- **Foco não volta.** Ao fechar, o foco deveria voltar para o botão "Confirmar" que abriu o modal. Sem isso, o usuário de teclado cai no começo da página.
- **Pedir um token que não existe.** O prompt de correção pede `var(--color-text-light)`, que **não existe** no `styles.css`. Se o agente obedecer sem criar o token, o texto fica com a cor padrão e o bug continua. Antes de pedir, confira os tokens.
- **`@HostListener` em projeto novo.** Funciona, mas as boas práticas atuais do Angular preferem o objeto `host` do decorator. O [projeto 05](../../05-ia-integrada-ao-app/docs/04-regras-do-agente-gemini-md.md) mostra um arquivo de regras que proíbe exatamente isso.

---

## 🧪 Exercício

O contraste problemático de verdade está no **menu lateral**, no tema claro:

```css
/* src/app/app.css */
aside {
    background-color: var(--color-primary);    /* #0A192F */
...
aside nav ul li a {
    color: var(--color-text);                  /* no tema claro: #0A192F */
```

Azul-noturno sobre azul-noturno: razão 1:1, o link fica invisível (no tema escuro, `--color-text` vira claro e funciona).

1. Crie o token que faltava, por exemplo `--color-text-on-primary`, e use-o no menu.
2. Meça o contraste no DevTools antes e depois.
3. Implemente o retorno de foco ao fechar o modal.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Prompt de a11y | [`prompts/a11y-component-generator.md`](../prompts/a11y-component-generator.md) | ARIA, teclado, tokens |
| ARIA no template | [`error-modal.html`](../src/app/components/error-modal/error-modal.html) | `alertdialog`, `aria-*`, `aria-hidden` |
| ESC e foco | [`error-modal.ts`](../src/app/components/error-modal/error-modal.ts) | `@HostListener`, `ngAfterViewInit` |
| Uso do modal | [`pix-transfer.html`](../src/app/pix-transfer/pix-transfer.html) | `(close)` e `@if` |
| Pedido de contraste | [`prompts/correcao_css.md`](../prompts/correcao_css.md) | Token inexistente `--color-text-light` |
| Contraste quebrado | [`app.css`](../src/app/app.css) | Menu lateral no tema claro |

---

⬅️ Anterior: [03 · Stitch e refatoração](./03-stitch-e-refatoracao.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [05 · Iterando com o agente no editor](./05-iterando-com-o-agente-no-editor.md)**
