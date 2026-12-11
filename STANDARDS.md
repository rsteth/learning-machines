# Standards

Rules every Learning Machines entry follows, on the page and in this repo. Finished pages are served by the companion website; the rules are kept here because all entries share them. For where to make edits, see [AGENTS.md](AGENTS.md).

Each entry is one of two kinds, and several rules below depend on which:

- **Teaching illustration.** The numbers are hand-authored or computed from a small model built for the page.
- **Measured experiment.** The numbers come from running real models on real data.

## The page

### Header

1. The header is three things in this order: the line `NN / short name`, the title, and one standfirst of a sentence or two, set at the size of the body text.
2. A hero figure, if there is one, follows the standfirst. Nothing else goes in the header.
3. The kind of entry is not stated in the header. The label on the closing notes carries it (rule 15).

### Sections

4. Every section has a number and a title. Numbers start at 01.
5. Every page has section links under the header, or under the hero figure if there is one. They list every numbered section, each as `NN / short label`. On a screen narrower than 1440px they are a bar that stays at the top while the page scrolls; from 1440px they stand in the left margin, in view while the page scrolls.
6. The link of the section being read is marked, by one script shared by every page. No page has a second bar of its own.

### Width

7. The main column is at most 1000px wide.
8. The header, figures, controls and panels fill the column. The text an article is written in (paragraphs, headings, lists, tables and notes) sits in a column at most 700px wide, centred in it.
9. Inside a panel, a drawing may sit beside its numbers or equations on a wide screen. On a narrow screen they stack, and each fills the panel.

### Figures

10. A figure is a drawing, chart or interactive panel the prose explains. Controls, readouts and question cards are not figures.
11. Every figure has a label above it, `fig. NN / title`. A caption below it is optional, for a note the prose does not give.
12. Figure numbers start at 01 and run in order down the page. A hero figure is fig. 01.
13. Prose that points at a figure uses its number.

### Closing

14. The closing notes are the last thing before the foot links. They are collapsed by default.
15. Their label is `Sources, assumptions & limits` on a teaching illustration and `Methods, assumptions & limits` on a measured experiment.
16. A teaching illustration keeps its sources in the closing notes. A measured experiment lists the papers and projects it cites in a final numbered section, in the order they appear, as `Authors. Title (linked), year.`
17. The foot of every page links to the previous entry, the next entry where there is one, and the index of all entries.
18. The closing notes of a measured experiment give the dataset, seed, environment and where the results are.

### In the page's head

19. The tab title is `Title · Learning Machines`, using the title exactly as it reads on the page.
20. Every page has a description, a canonical address, and the title, description and image used when the page is shared.

## The repo

21. Each entry has its own folder under `experiments/`, named the same as the page's address on the site.
22. Each folder has a README titled `NN / Title`, with the same title as the page.
23. Each README uses these headings in this order, leaving out any that don't apply: Run, What is real or measured, Assumptions, Website integration, Sources and license.
24. The first line under the title says whether the entry is a teaching illustration or a measured experiment.
25. A measured experiment's README gives its dataset, seed, environment and results, and says what has to be installed or downloaded to rerun it.
26. The top-level README lists every entry with its number, title, kind and what it needs to run.
