Contributing to LAB

Thank you for your interest in contributing to LAB! Whether you are adding a new machine learning experiment notebook, improving reference materials, or building features in the showcase app, your contributions are welcome.

Repository Structure

• experiment/ — Jupyter notebooks covering ML fundamentals, reference notes, and hands-on problem-solving projects.
• showcase/ — Interactive web module bundled with the project.

Getting Started

1. Fork the repository on GitHub and clone your fork locally:bash
git clone https://github.com<your-username>/Lab.git
cd Lab
Use code with caution.
2. Create a new branch for your work:bash
git checkout -b feat/your-feature-name
Use code with caution.

Development Setup


Working on showcase/

Ensure you have uv and Node.js installed, then install dependencies and start the dev server:
bash
cd showcase
uv sync
npm install
npm run dev
Use code with caution.

Working on experiment/ Notebooks

• Launch Jupyter or your preferred notebook editor from the repository root.
• Keep notebooks structured with clear Markdown explanations, reference links, and reproducible code cells.

Contribution Guidelines


Jupyter Notebooks (experiment/)

• Clear outputs before committing: Strip bulky cell outputs (especially large plots or logs) unless they are essential for demonstrating a visual result.
• Run top-to-bottom: Restart the kernel and run all cells from start to finish before submitting to ensure there are no hidden state errors.
• Avoid large datasets: Do not commit large raw datasets or model weights directly to the repository—link to external sources or use lightweight sample data instead.

Showcase Module (showcase/)

• Keep changes modular and test that npm run dev builds and runs cleanly without errors.
• Never commit .env files, API keys, or local credentials.

Commit Messages & Pull Requests

• Write clear, descriptive commit messages (e.g., feat: add linear regression notebook, fix: resolve showcase build warning).
• Open a Pull Request against the main branch with a brief summary of what you added or changed.

Questions or Ideas?

If you want to propose a new experiment or report an issue, feel free to open an Issue on GitHub before starting major work.
