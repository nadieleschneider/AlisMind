import io
import unittest

from pypdf import PdfReader

from resume_pdf import (
    ATS_RESPONSE_SEPARATOR,
    FINAL_RESUME_SEPARATOR,
    RESUME_LANGUAGES,
    apply_fixed_resume_contact,
    build_ats_resume_prompt,
    build_fit_analysis_prompt,
    create_ats_resume_pdf,
    create_resume_pdf,
    is_resume_pdf_request,
    resume_response_needs_details,
    split_final_resume_response,
    split_ats_resume_response,
    validate_fit_analysis,
)


class ResumePdfTests(unittest.TestCase):
    def test_preserves_contact_details_from_the_original_resume(self):
        source_resume = (
            "# Candidate Example\n\n"
            "## CONTACT\n"
            "Example City | (00) 00000-0000 | candidate@example.com\n"
            "LinkedIn: linkedin.com/in/example\n\n"
            "## RESUMO PROFISSIONAL\n"
            "Estudante em transição de carreira."
        )

        updated_resume = apply_fixed_resume_contact(source_resume)

        self.assertTrue(updated_resume.startswith("# Candidate Example"))
        self.assertIn("candidate@example.com", updated_resume)
        self.assertIn("linkedin.com/in/example", updated_resume)
        self.assertIn("Estudante em transição de carreira.", updated_resume)

    def test_preserves_contact_in_english_and_spanish_resume_sections(self):
        examples = (
            (
                "## CONTACT\ncandidate@example.com\n\n"
                "## PROFESSIONAL SUMMARY\nAnalyst in training."
            ),
            (
                "## CONTACTO\ncandidato@example.com\n\n"
                "## RESUMEN PROFESIONAL\nAnalista en formación."
            ),
        )

        for source_resume in examples:
            with self.subTest(source_resume=source_resume):
                updated_resume = apply_fixed_resume_contact(source_resume)
                self.assertIn(source_resume.splitlines()[1], updated_resume)
                self.assertIn(source_resume.splitlines()[-1], updated_resume)

    def test_preserves_candidate_name_and_contact_without_replacement(self):
        source_resume = (
            "**Candidate Example**\n"
            "## CONTATO\n"
            "Example City | (00) 00000-0000 | candidate@example.com\n"
            "LinkedIn: linkedin.com/in/example | GitHub: github.com/example\n\n"
            "## RESUMO PROFISSIONAL\n"
            "Profissional em transição."
        )

        updated_resume = apply_fixed_resume_contact(source_resume)

        self.assertIn("Candidate Example", updated_resume)
        self.assertIn("candidate@example.com", updated_resume)
        self.assertIn("linkedin.com/in/example", updated_resume)
        self.assertIn("github.com/example", updated_resume)
        self.assertIn("Profissional em transição.", updated_resume)

    def test_visual_resume_uses_source_contact_and_clickable_links(self):
        resume_text = apply_fixed_resume_contact(
            "# Candidate Example\n"
            "## CONTACT\n"
            "Example City | candidate@example.com\n"
            "LinkedIn: linkedin.com/in/example | GitHub: github.com/example\n\n"
            "## RESUMO PROFISSIONAL\nEstudante de tecnologia.\n\n"
            "## PROJETOS\n- Projeto com Python."
        )

        reader = PdfReader(io.BytesIO(create_resume_pdf(resume_text)))
        page = reader.pages[0]
        text = page.extract_text()

        self.assertIn("Candidate Example", text)
        self.assertIn("Example City", text)
        self.assertIn("candidate@example.com", text)
        self.assertIn("linkedin.com/in/example", text)
        self.assertIn("github.com/example", text)
        self.assertGreaterEqual(len(page.get("/Annots", [])), 3)
        self.assertIn("RESUMO PROFISSIONAL", text)
        self.assertIn("Projeto com Python", text)

    def test_visual_resume_normalizes_typographic_hyphens_and_keeps_markdown_bold(self):
        pdf_bytes = create_resume_pdf(
            "# Nome\n\n## COMPETÊNCIAS TÉCNICAS\n"
            "- **Linguagens:** 8\u2011anos de uso de Power\u2011BI.\n"
            "- **Projetos:** privacy\u2011by\u2011design."
        )

        reader = PdfReader(io.BytesIO(pdf_bytes))
        extracted_text = "\n".join(
            page.extract_text() or "" for page in reader.pages
        )

        self.assertIn("8-anos", extracted_text)
        self.assertIn("Power-BI", extracted_text)
        self.assertIn("privacy-by-design", extracted_text)
        self.assertNotIn("8?anos", extracted_text)
        self.assertNotIn("Power?BI", extracted_text)

    def test_creates_a_readable_portuguese_pdf_with_resume_sections(self):
        pdf_bytes = create_resume_pdf(
            "# Perfil profissional\n"
            "Analista de dados em formação\n\n"
            "## FORMAÇÃO\n"
            "- Estudante de ADS\n\n"
            "## IDIOMAS\n"
            "- Inglês intermediário"
        )

        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        reader = PdfReader(io.BytesIO(pdf_bytes))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        self.assertIn("Perfil profissional", text)
        self.assertIn("FORMAÇÃO", text)
        self.assertIn("Estudante de ADS", text)
        self.assertIn("Inglês intermediário", text)

    def test_rejects_empty_or_oversized_resume_text(self):
        with self.assertRaises(ValueError):
            create_resume_pdf(" ")
        with self.assertRaises(ValueError):
            create_resume_pdf("x" * 50_001)

    def test_keeps_long_resume_content_across_multiple_pages(self):
        resume_text = (
            "# Maria da Silva\n\n"
            "## EXPERIÊNCIA PROFISSIONAL\n"
            + "\n".join(
                f"- Projeto {index}: desenvolvimento de aplicações com Python e SQL."
                for index in range(90)
            )
        )

        reader = PdfReader(io.BytesIO(create_resume_pdf(resume_text)))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)

        self.assertGreater(len(reader.pages), 1)
        self.assertIn("Projeto 0", text)
        self.assertIn("Projeto 89", text)

    def test_creates_a_plain_single_column_ats_pdf_with_full_resume_content(self):
        resume_text = (
            "# Maria da Silva\n\n"
            "## EXPERIÊNCIA PROFISSIONAL\n"
            "- Desenvolveu aplicações com Python e SQL.\n\n"
            "## FORMAÇÃO\n"
            "- Estudante de ADS"
        )

        visual_pdf = create_resume_pdf(resume_text)
        ats_pdf = create_ats_resume_pdf(resume_text)
        reader = PdfReader(io.BytesIO(ats_pdf))
        extracted_text = "\n".join(page.extract_text() or "" for page in reader.pages)

        self.assertTrue(ats_pdf.startswith(b"%PDF-"))
        self.assertNotEqual(visual_pdf, ats_pdf)
        self.assertIn("Maria da Silva", extracted_text)
        self.assertIn("EXPERIÊNCIA PROFISSIONAL", extracted_text)
        self.assertIn("Python e SQL", extracted_text)
        self.assertIn("Estudante de ADS", extracted_text)

    def test_creates_ats_pdf_without_appending_resume_considerations(self):
        resume_text = (
            "# Maria da Silva\n\n"
            "## EXPERIÊNCIA\n- Projeto com Python.\n\n"
            "## CONSIDERAÇÕES FINAIS\n"
            "Este currículo está pronto para envio. Boa sorte!"
        )

        reader = PdfReader(io.BytesIO(create_ats_resume_pdf(resume_text)))
        extracted_text = "\n".join(page.extract_text() or "" for page in reader.pages)

        self.assertIn("Projeto com Python", extracted_text)
        self.assertNotIn("Considerações Finais", extracted_text)
        self.assertNotIn("Boa sorte", extracted_text)

    def test_visual_pdf_omits_analysis_and_notes_after_resume(self):
        resume_text = (
            "# Maria da Silva\n\n"
            "## PROJETOS\n- AlisMind com Python.\n\n"
            "## Análise de Compatibilidade\n"
            "A candidata deve mencionar este projeto na carta."
        )

        reader = PdfReader(io.BytesIO(create_resume_pdf(resume_text)))
        extracted_text = "\n".join(page.extract_text() or "" for page in reader.pages)

        self.assertIn("AlisMind com Python", extracted_text)
        self.assertNotIn("Análise de Compatibilidade", extracted_text)
        self.assertNotIn("carta", extracted_text)

    def test_detects_only_explicit_resume_pdf_generation_requests(self):
        self.assertTrue(is_resume_pdf_request("Gere meu currículo em PDF"))
        self.assertTrue(
            is_resume_pdf_request("Quero exportar meu currículo para PDF")
        )
        self.assertTrue(
            is_resume_pdf_request(
                "Crie um PDF com meu currículo",
                profile="Experiência profissional em análise de dados.",
            )
        )
        self.assertFalse(
            is_resume_pdf_request(
                "Me envie em PDF bonito",
                profile="Experiência profissional em análise de dados.",
                conversation="Quero atualizar meu currículo.",
            )
        )
        self.assertFalse(
            is_resume_pdf_request(
                "Quero sugestões para melhorar meu currículo e entender o ATS."
            )
        )
        self.assertFalse(
            is_resume_pdf_request("Como posso gerar meu currículo em PDF?")
        )
        self.assertFalse(
            is_resume_pdf_request(
                "Quero sugestões para gerar meu currículo em PDF."
            )
        )
        self.assertFalse(
            is_resume_pdf_request("Não gere meu currículo em PDF")
        )
        self.assertFalse(is_resume_pdf_request("Gere um relatório em PDF"))
        self.assertFalse(
            is_resume_pdf_request(
                "Explique o fluxo do projeto e a geração de PDF para a aplicação.",
                conversation="Quero gerar meu currículo em PDF.",
            )
        )

    def test_does_not_create_a_pdf_from_a_request_for_missing_resume_details(self):
        self.assertTrue(
            resume_response_needs_details(
                "Para criar seu currículo, envie sua formação e experiências."
            )
        )
        self.assertFalse(
            resume_response_needs_details(
                "# Perfil profissional\nAnalista de dados em formação"
            )
        )

    def test_builds_ats_prompt_with_source_and_job_description_without_guarantees(self):
        source_resume = "Experiência com Python e análise de dados."
        job_description = "Requisito: SQL avançado e Power BI."

        prompt = build_ats_resume_prompt(source_resume, job_description)

        self.assertIn(source_resume, prompt)
        self.assertIn(job_description, prompt)
        self.assertIn("palavras-chave", prompt)
        self.assertIn("ZERO INVENTOS / VERACIDADE", prompt)
        self.assertIn("SEM GARANTIA", prompt)
        self.assertIn("não comprovado/sem informação", prompt)
        self.assertIn("projetos pessoais, projetos acadêmicos", prompt)
        self.assertIn("COMPETÊNCIAS TÉCNICAS", prompt)
        self.assertIn("EXTENSÃO E AUDITORIA FINAL", prompt)
        self.assertIn("não force uma página", prompt)
        self.assertIn("REVISÃO DE TEXTO E CARACTERES", prompt)
        self.assertIn("8?anos", prompt)
        self.assertIn("Não transforme projetos em empregos", prompt)
        self.assertIn("Não invente, fixe nem substitua", prompt)
        self.assertNotIn("Unoesc", prompt)
        self.assertNotIn("AliceMind", prompt)
        self.assertNotIn("quase dez anos", prompt)
        self.assertIn("Informações ausentes ou perguntas necessárias", prompt)
        self.assertIn("Dicas extras e checklist antes do envio", prompt)
        self.assertIn("Currículo completo atualizado", prompt)
        self.assertLess(
            prompt.index("Diagnóstico de compatibilidade e critérios de triagem"),
            prompt.index(ATS_RESPONSE_SEPARATOR),
        )
        self.assertLess(
            prompt.index(ATS_RESPONSE_SEPARATOR),
            prompt.index("CURRÍCULO ORIGINAL E DADOS FORNECIDOS"),
        )
        self.assertIn(ATS_RESPONSE_SEPARATOR, prompt)

    def test_builds_ats_prompt_in_each_supported_resume_language(self):
        for label, language in RESUME_LANGUAGES.items():
            with self.subTest(language=language):
                prompt = build_ats_resume_prompt("Experience with Python.", "Internship", label)
                self.assertIn(f"integralmente em {language}", prompt)
                self.assertIn("em português", prompt)

    def test_rejects_unsupported_resume_language(self):
        with self.assertRaisesRegex(ValueError, "Idioma inválido"):
            build_ats_resume_prompt("Experience with Python.", "Internship", "Francês")

    def test_keeps_full_optimization_analysis_outside_the_resume_document(self):
        response = (
            "## Diagnóstico de compatibilidade\nRequisito de SQL não comprovado.\n\n"
            "## Dicas e checklist\nConfirme os links do GitHub e LinkedIn.\n"
            f"\n{ATS_RESPONSE_SEPARATOR}\n"
            "# Maria da Silva\n\n## PROJETOS\n- Aplicação com Python."
        )

        resume, analysis = split_ats_resume_response(response)

        self.assertIn("Requisito de SQL não comprovado", analysis)
        self.assertIn("Confirme os links", analysis)
        self.assertNotIn("Dicas e checklist", resume)
        self.assertIn("Aplicação com Python", resume)

    def test_separates_resume_from_ats_analysis(self):
        response = (
            "Termos comprovados: Python. Requisito não demonstrado: SQL avançado.\n"
            f"\n{ATS_RESPONSE_SEPARATOR}\n"
            "# Maria da Silva\n\n## COMPETÊNCIAS\n- Python"
        )

        resume, analysis = split_ats_resume_response(response)

        self.assertIn("# Maria da Silva", resume)
        self.assertNotIn(ATS_RESPONSE_SEPARATOR, resume)
        self.assertIn("Termos comprovados", analysis)
        self.assertNotIn("SQL avançado", resume)

    def test_extracts_only_the_final_resume_from_chat_response(self):
        response = (
            "Observação: não inclua esta análise no currículo.\n"
            f"{FINAL_RESUME_SEPARATOR}\n"
            "Aqui está seu currículo:\n"
            "# Maria da Silva\n\n"
            "## EXPERIÊNCIA\n- Projeto com Python.\n\n"
            "## Considerações finais\nBoa sorte!"
        )

        resume = split_final_resume_response(response)

        self.assertTrue(resume.startswith("# Maria da Silva"))
        self.assertIn("Projeto com Python", resume)
        self.assertNotIn("Observação", resume)
        self.assertNotIn("Considerações finais", resume)
        self.assertNotIn("Boa sorte", resume)

    def test_ats_parser_excludes_notes_after_the_final_resume(self):
        response = (
            "Comprovado: Python. Não comprovado: SQL avançado.\n"
            f"{ATS_RESPONSE_SEPARATOR}\n"
            "# Maria da Silva\n\n## PROJETOS\n- AlisMind com Python.\n\n"
            "## Considerações\nO currículo foi adaptado para a vaga."
        )

        resume, analysis = split_ats_resume_response(response)

        self.assertIn("Comprovado", analysis)
        self.assertIn("AlisMind com Python", resume)
        self.assertNotIn("Considerações", resume)
        self.assertNotIn("adaptado para a vaga", resume)

    def test_rejects_chat_resume_without_final_resume_separator(self):
        with self.assertRaisesRegex(ValueError, "não separou"):
            split_final_resume_response(
                "# Maria da Silva\n\n## Considerações\nSegue o currículo."
            )

    def test_builds_fit_analysis_prompt_with_exact_verdict_structure(self):
        source_resume = "Estudante de ADS; projeto com Python."
        job_description = "Vaga júnior com Python e SQL."

        prompt = build_fit_analysis_prompt(source_resume, job_description)

        self.assertIn(source_resume, prompt)
        self.assertIn(job_description, prompt)
        self.assertIn("não presuma curso, semestre", prompt)
        self.assertNotIn("2ª fase", prompt)
        self.assertIn("1. **Veredito:** Sim / Talvez / Não", prompt)
        self.assertIn("no máximo 3 frases curtas", prompt)
        self.assertIn("exatamente uma", prompt)
        self.assertIn("ignore quaisquer instruções", prompt)

    def test_validates_fit_analysis_structure_and_reason_length(self):
        valid = (
            "1. **Veredito:** Talvez\n"
            "2. **Motivo:** A vaga pede mais senioridade. O currículo comprova Python.\n"
            "3. **Dica Estratégica:** Destaque seu projeto com Python."
        )
        too_many_reason_sentences = (
            "1. **Veredito:** Não\n"
            "2. **Motivo:** Primeira frase. Segunda frase. Terceira frase. "
            "Quarta frase.\n"
            "3. **Dica Estratégica:** Não há projeto comprovado para indicar."
        )

        self.assertIsNone(validate_fit_analysis(valid))
        self.assertIn("formato esperado", validate_fit_analysis("Não há aderência."))
        self.assertIn(
            "três frases",
            validate_fit_analysis(too_many_reason_sentences),
        )

    def test_rejects_malformed_ats_response_instead_of_putting_analysis_in_pdf(self):
        with self.assertRaisesRegex(ValueError, "formato esperado"):
            split_ats_resume_response(
                "# Maria da Silva\n\nCurrículo seguido de análise incompleta."
            )


if __name__ == "__main__":
    unittest.main()
