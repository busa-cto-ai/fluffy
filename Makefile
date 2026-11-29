FLUFFY_PDF := Fluffy_Feasibility_Study.pdf
FLUFFY_FIGURES := docs/figures/fluffy-b4-architecture.svg docs/figures/fluffy-b4-interruption.svg

.PHONY: fluffy-paper
fluffy-paper: $(FLUFFY_PDF)

$(FLUFFY_PDF): Fluffy_Feasibility_Study.md scripts/render_fluffy_pdf.mjs scripts/fluffy-paper.html package-lock.json $(FLUFFY_FIGURES)
	node scripts/render_fluffy_pdf.mjs $< $@ docs/figures https://github.com/busa-cto-ai/fluffy/blob/main/
