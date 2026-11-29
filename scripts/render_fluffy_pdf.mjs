#!/usr/bin/env node

import { execFileSync } from "node:child_process";
import { basename, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const [input, output, figures, sourceUrl] = process.argv.slice(2);
if (!input || !output || !figures) {
  throw new Error("Usage: render_fluffy_pdf.mjs INPUT.md OUTPUT.pdf FIGURE_DIR [SOURCE_DIRECTORY_URL]");
}

const template = join(dirname(fileURLToPath(import.meta.url)), "fluffy-paper.html");
const html = execFileSync("pandoc", [
  input,
  "--from=markdown+gfm_auto_identifiers-implicit_figures-smart",
  "--to=html5",
  "--mathml",
  "--wrap=none",
  "--standalone",
  "--template", template,
], { encoding: "utf8" });

const articleUrl = "https://busa-cto-ai.github.io/editorial/fluffy/";
const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  // Serve the manuscript and its figures from the checkout inside Chromium.
  await page.route("**/*", async (route) => {
    const url = new URL(route.request().url());
    const filename = basename(url.pathname);
    if (url.href === articleUrl) {
      await route.fulfill({ body: html, contentType: "text/html; charset=utf-8" });
    } else if (url.origin === new URL(articleUrl).origin && /^fluffy-b4-[a-z-]+\.svg$/.test(filename)) {
      await route.fulfill({ path: join(figures, filename) });
    } else {
      await route.abort();
    }
  });
  await page.goto(articleUrl);
  await page.evaluate(async (sourceUrl) => {
    const repeatedTitle = document.querySelector("main > h1:first-child");
    if (repeatedTitle?.textContent === document.title) repeatedTitle.remove();
    const title = document.querySelector("header h1");
    const parts = title.textContent.split(/(\b(?:[\w]+-)+[\w]+\b)/);
    title.replaceChildren(...parts.map((part, index) => {
      if (index % 2 === 0) return part;
      const compound = document.createElement("span");
      compound.textContent = part;
      return compound;
    }));

    const heading = document.getElementById("abstract");
    if (heading) {
      const abstract = document.createElement("section");
      abstract.className = "abstract";
      abstract.setAttribute("aria-labelledby", heading.id);
      heading.before(abstract);
      let block = heading;
      do {
        const next = block.nextElementSibling;
        abstract.append(block);
        block = next;
      } while (block && block.tagName !== "H2");
    }

    const publication = document.querySelector("time");
    publication.textContent = new Intl.DateTimeFormat("en-GB", {
      day: "numeric", month: "long", year: "numeric", timeZone: "UTC",
    }).format(new Date(publication.dateTime));

    if (sourceUrl) {
      for (const link of document.querySelectorAll("main a[href]")) {
        const href = link.getAttribute("href");
        if (!/^(?:#|[a-z][a-z0-9+.-]*:|\/\/)/i.test(href)) {
          link.href = new URL(href, sourceUrl).href;
        }
      }
    }

    await Promise.all([...document.images].map((img) => {
      img.loading = "eager";
      return img.decode();
    }));
    try {
      await Promise.all([
        '11pt "Paper Roman"',
        'bold 11pt "Paper Roman"',
        'italic 11pt "Paper Roman"',
        'bold italic 11pt "Paper Roman"',
        '22pt "Paper Title"',
        '10pt "Paper Mono"',
        '11pt "Paper Math"',
      ].map((font) => document.fonts.load(font)));
    } catch (error) {
      throw new Error("Install the Latin Modern OpenType fonts (fonts-lmodern on Linux) before generating the paper.", {
        cause: error,
      });
    }
    await document.fonts.ready;
  }, sourceUrl);
  await page.pdf({ path: output, preferCSSPageSize: true, printBackground: true, outline: true, tagged: true });
  console.log(`Wrote ${output}`);
} finally {
  await browser.close();
}
