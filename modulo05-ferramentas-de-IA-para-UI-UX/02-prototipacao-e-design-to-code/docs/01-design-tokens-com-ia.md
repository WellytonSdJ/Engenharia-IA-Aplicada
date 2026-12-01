# Design tokens com IA — o contrato visual que toda tela assina

> Este doc cobre a primeira etapa da unidade: transformar um briefing de marca em tokens CSS. Arquivos: [`briefing/branding-briefing.txt`](../briefing/branding-briefing.txt), [`prompts/design-tokens-generator.md`](../prompts/design-tokens-generator.md) e [`src/styles.css`](../src/styles.css).
>
> **Em 30 segundos**
>
> - **Design token** é uma decisão de design com nome: `--color-primary` em vez de `#0A192F`.
> - O nome é **semântico** (para que serve), não visual (que cor é). Trocar o azul não quebra o nome.
> - Aqui os tokens são **CSS Custom Properties** no `:root`, com tema escuro via `prefers-color-scheme`.
> - A IA transforma o briefing em tokens em segundos. O difícil é fazer **todo o resto** usá-los, e usar só os que existem.

---

## O que é

O briefing de marca é um texto:

```text
// briefing/branding-briefing.txt (trecho)
A cor principal é um azul noturno profundo (#0A192F), e a cor de destaque para ações principais é um verde neon vibrante (#64FFDA).
Para erros, usaremos um vermelho clássico (#FF6B6B).
Precisamos de espaçamentos baseados em múltiplos de 4px (Pequeno: 8px, Médio: 16px, Grande: 24px, Extra-Grande: 32px).
```

Um **design token** pega cada decisão dessas e dá um nome a ela. Os componentes usam o nome, nunca o valor.

**Analogia: as constantes do seu código.** Você não espalha `0.15` pelo código para a taxa de juros; cria `TAXA_JUROS = 0.15`. Se a taxa mudar, muda num lugar. Token é a mesma ideia, aplicada a cor, fonte e espaço. E, como uma boa constante, o nome diz **o papel**, não o valor: `TAXA_JUROS`, não `QUINZE_POR_CENTO`.

| Nome visual (ruim) | Nome semântico (bom) | Por quê |
| --- | --- | --- |
| `--color-blue` | `--color-primary` | Se a marca virar roxa, `--color-blue: purple` é uma mentira |
| `--green-neon` | `--color-action` | Diz **onde** usar: botões e destaques de ação |
| `--space-16` | `--spacing-medium` | O componente pensa em "médio", não em pixels |

> ✅ **Checkpoint**: token = constante de design com nome de **função**. Componente usa `var(--nome)`, nunca o valor cru.

---

## Como está no projeto

### O prompt

```markdown
<!-- prompts/design-tokens-generator.md -->
1. **Nomenclatura Semântica:** Não use nomes atrelados à cor (ex: `--color-blue`). Use nomes semânticos atrelados à função (ex: `--color-primary`, `--color-background-dark`).
2. **Escala e Tipografia:** Defina as variáveis de fonte e crie uma escala de espaçamento clara.
3. **Temas:** Estruture as variáveis dentro do seletor `:root` para suportar nativamente a troca de temas no navegador.

# FORMATO DE SAÍDA
Gere apenas código CSS puro válido. Sem explicações adicionais.
```

As mesmas 4 peças do [projeto 01](../../01-discovery-e-refinamento/docs/01-refinamento-de-requisitos-com-ia.md): papel (Design System Engineer), objetivo, diretrizes e formato ("apenas CSS, sem explicação", para colar direto no arquivo).

### O resultado

```css
/* src/styles.css */
:root {
    /* Cores - Nomes Semânticos */
    --color-primary: #0A192F;
    --color-action: #64FFDA;
    --color-error: #FF6B6B;

    /* Temas Padrão (Modo Claro) */
    --color-background: #F8F9FA;
    --color-text: #0A192F;

    /* Tipografia */
    --font-heading: 'Montserrat', sans-serif;
    --font-body: 'Inter', sans-serif;

    /* Escala de Espaçamento (Múltiplos de 4px) */
    --spacing-small: 8px;
    --spacing-medium: 16px;
    --spacing-large: 24px;
    --spacing-extra-large: 32px;
}

@media (prefers-color-scheme: dark) {
    :root {
        /* Temas para Modo Escuro */
        --color-background: #112240;
        --color-text: #F8F9FA;
    }
}
```

| Parte | O que faz |
| --- | --- |
| `:root` | Declara as variáveis no topo do documento: todo elemento herda |
| `var(--color-text)` | Lê a variável **na hora de pintar**, não na hora de compilar |
| `@media (prefers-color-scheme: dark)` | Se o SO está em modo escuro, **sobrescreve** só os tokens que mudam |

O pulo do gato do tema escuro: nenhum componente sabe que ele existe. Eles pedem `var(--color-background)`, e quem decide o valor é o `:root`.

```text
SO em modo claro ─► :root { --color-background: #F8F9FA }  ─┐
SO em modo escuro ─► :root { --color-background: #112240 }  ─┼─► .modal-dialog { background-color: var(--color-background) }
                                                             ┘     (o componente nem fica sabendo)
```

### Os componentes consumindo os tokens

```css
/* src/app/components/error-modal/error-modal.css */
    background-color: var(--color-background);
    color: var(--color-text);
    font-family: var(--font-body);

    padding: var(--spacing-large);
    border-left: var(--spacing-small) solid var(--color-error);
```

Todo prompt de componente da unidade repete a mesma frase: **"É ESTRITAMENTE PROIBIDO usar cores hexadecimais absolutas. Leia o `src/styles.css` e consuma as nossas variáveis"**. Os tokens só valem se essa regra viaja em todo pedido.

### Derivando cor sem hex: `color-mix()`

O Figma pedia uma borda cinza-clara e uma data cinza. Não existe token para isso. Em vez de inventar um hex, o extrato **deriva** do token de texto:

```css
/* src/app/pix-history/pix-history.component.css */
    border-bottom: 1px solid color-mix(in srgb, var(--color-text) 15%, transparent);
    ...
    color: color-mix(in srgb, var(--color-text) 60%, transparent);
```

`color-mix(in srgb, A 15%, transparent)` = 15% da cor A, o resto transparente. No tema escuro, `--color-text` vira branco e a borda continua sutil, de graça.

> ✅ **Checkpoint**: precisa de uma variação de um token? Derive com `color-mix()`; não crie um hex novo.

---

## ⚠️ Pegadinhas

Todas estas estão **no código do projeto**, geradas pela IA:

- **Token que não existe.** O extrato usa `padding: 0 var(--spacing-lg)`. O token é `--spacing-large`. `var()` de uma variável inexistente não dá erro: o valor vira inválido e o navegador usa o padrão (aqui, zero). Silencioso e difícil de achar.
- **`rgba()` com token hex.** O comprovante tem `border: 1px solid rgba(var(--color-primary), 0.1)`. Mas `--color-primary` é `#0A192F`, e `rgba(#0A192F, 0.1)` não é CSS válido: a borda some. O jeito certo é `color-mix(in srgb, var(--color-primary) 10%, transparent)`.
- **Burlar a regra do hex com `rgba` literal.** O mesmo arquivo tem `rgba(10, 25, 47, 0.05)` e `rgba(100, 255, 218, 0.1)`. São o `--color-primary` e o `--color-action` escritos em RGB. A regra "sem hex" foi cumprida na letra e violada no espírito: se a marca mudar, essas cores ficam para trás.
- **Pixels soltos que escaparam.** `gap: 12px` e `font-size: 16px` no extrato vieram direto do Figma. O Figma pede 12px e a escala do briefing não tem 12px: ou a escala ganha um token, ou o design se ajusta. A IA não toma essa decisão por você.

💡 Para pegar esses casos sem ler CSS linha a linha: `grep -rn "#[0-9a-fA-F]\{3,6\}\|rgba(\|[0-9]px" src/app` lista todo valor cru; e um linter de CSS com regra de "variável desconhecida" pega o `--spacing-lg`.

---

## 🧪 Exercício

1. Corrija as três pegadinhas: `--spacing-lg` → `--spacing-large`; o `rgba(var(...))` e os `rgba` literais → `color-mix()`.
2. O briefing define cor de texto **branca** para o modo escuro (`#FFF`), e o token ficou `#F8F9FA`. Decida qual vale e ajuste um dos dois. Quem é a fonte da verdade: o briefing ou o código?
3. Adicione um token `--spacing-gap-icon: 12px` (ou ajuste para 8px/16px) e remova os pixels soltos do extrato.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Briefing | [`briefing/branding-briefing.txt`](../briefing/branding-briefing.txt) | Cores, fontes e escala em texto |
| Prompt | [`prompts/design-tokens-generator.md`](../prompts/design-tokens-generator.md) | Nomes semânticos, `:root`, "apenas CSS" |
| Tokens + tema escuro | [`src/styles.css`](../src/styles.css) | `:root` e `@media (prefers-color-scheme: dark)` |
| `color-mix()` | [`pix-history.component.css`](../src/app/pix-history/pix-history.component.css) | Borda e data derivadas de `--color-text` |
| Token inexistente | [`pix-history.component.css`](../src/app/pix-history/pix-history.component.css) | `var(--spacing-lg)` |
| `rgba` inválido e literal | [`pix-receipt.css`](../src/app/pix-receipt/pix-receipt.css) | `.receipt-card`, `.success-icon`, `.divider` |

---

⬅️ Anterior: [00 · Por onde começar](./00-START-HERE.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [02 · Figma para código](./02-figma-para-codigo.md)**
