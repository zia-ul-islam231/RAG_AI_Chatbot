const { Builder, By, until } = require("selenium-webdriver");
const fs = require("fs");

async function main() {
    const driver = await new Builder().forBrowser("chrome").build();
    const results = [];

    async function test(id, description, action) {
        try {
            await action();
            results.push({ id, description, status: "PASS" });
            console.log(`PASS: ${id} - ${description}`);
        } catch (error) {
            results.push({
                id,
                description,
                status: "FAIL",
                error: error.message
            });

            console.log(`FAIL: ${id} - ${error.message}`);

            const screenshot = await driver.takeScreenshot();
            fs.writeFileSync(`screenshot_${id}.png`, screenshot, "base64");
        }
    }

    try {
        await driver.get("http://localhost:8501");

        await driver.wait(
            until.elementLocated(By.css('[data-testid="stApp"]')),
            15000
        );

        // SEL01: Negative test - question without PDF
        await test("SEL01", "Question before PDF upload", async () => {
            const input = await driver.wait(
                until.elementLocated(
                    By.css('[data-testid="stTextInput"] input')
                ),
                10000
            );

            await input.sendKeys("Explain this document");

            const submit = await driver.findElement(
                By.css('[data-testid="stFormSubmitButton"] button')
            );

            await submit.click();

            await driver.wait(
                until.elementLocated(
                    By.xpath("//*[contains(text(),'Please upload a PDF first.')]")
                ),
                10000
            );
        });

        // SEL02: Positive test - select Urdu
        await test("SEL02", "Select Urdu language", async () => {
            const selectbox = await driver.findElement(
                By.css('[data-testid="stSelectbox"]')
            );

            await selectbox.click();

            const urdu = await driver.wait(
                until.elementLocated(
                    By.xpath("//*[@role='option' and contains(.,'Urdu')]")
                ),
                5000
            );

            await urdu.click();
        });

        // SEL03: Verify PDF uploader is available
        await test("SEL03", "PDF upload control is available", async () => {
            await driver.wait(
                until.elementLocated(
                    By.css('[data-testid="stFileUploader"] input[type="file"]')
                ),
                10000
            );
        });

        // SEL04: Verify clear conversation control
        await test("SEL04", "Clear conversation button is available", async () => {
            await driver.wait(
                until.elementLocated(
                    By.xpath("//button[contains(.,'Clear conversation')]")
                ),
                10000
            );
        });


        // SEL05: Upload a real PDF and verify processing
        await test("SEL05", "Upload valid PDF successfully", async () => {
            const pdfPath = "/Users/ziaulislam/Desktop/Agents.pdf";

            if (!fs.existsSync(pdfPath)) {
                throw new Error("Agents.pdf was not found.");
            }

            const uploader = await driver.findElement(
                By.css('[data-testid="stFileUploader"] input[type="file"]')
            );

            await uploader.sendKeys(pdfPath);

            await driver.wait(
                until.elementLocated(
                    By.xpath("//*[contains(text(),'Your document is ready!')]")
                ),
                120000
            );

            const screenshot = await driver.takeScreenshot();
            fs.writeFileSync(
                "selenium_SEL05_upload.png",
                screenshot,
                "base64"
            );
        });


        // SEL06: Ask a question and verify chatbot answer
        await test("SEL06", "Chatbot generates an answer from uploaded PDF", async () => {
            const input = await driver.wait(
                until.elementLocated(
                    By.css('[data-testid="stTextInput"] input')
                ),
                10000
            );

            const oldMessages = await driver.findElements(
                By.css('[data-testid="stChatMessage"]')
            );

            await input.sendKeys("What is the main topic of this PDF? Answer briefly.");

            const submit = await driver.findElement(
                By.css('[data-testid="stFormSubmitButton"] button')
            );

            await submit.click();

            await driver.wait(async () => {
                const messages = await driver.findElements(
                    By.css('[data-testid="stChatMessage"]')
                );

                return messages.length >= oldMessages.length + 2;
            }, 120000);

            const messages = await driver.findElements(
                By.css('[data-testid="stChatMessage"]')
            );

            const answer = await messages[messages.length - 1].getText();

            if (!answer.trim()) {
                throw new Error("Chatbot response is empty.");
            }

            fs.writeFileSync(
                "selenium_SEL06_answer.png",
                await driver.takeScreenshot(),
                "base64"
            );

            console.log("Chatbot answer verified:", answer);
        });


        // SEL07: Clear conversation and verify chat history disappears
        await test("SEL07", "Clear conversation removes chat history", async () => {
            const clearButton = await driver.wait(
                until.elementLocated(
                    By.xpath("//button[contains(.,'Clear conversation')]")
                ),
                10000
            );

            await clearButton.click();

            await driver.wait(async () => {
                const messages = await driver.findElements(
                    By.css('[data-testid="stChatMessage"]')
                );
                return messages.length === 0;
            }, 15000);

            const screenshot = await driver.takeScreenshot();

            fs.writeFileSync(
                "selenium_SEL07_clear.png",
                screenshot,
                "base64"
            );
        });


        // SEL08: Diagnose non-PDF upload behavior
        await test("SEL08", "Inspect non-PDF upload rejection", async () => {
            const uploader = await driver.findElement(
                By.css('[data-testid="stFileUploader"] input[type="file"]')
            );

            const invalidPath =
                "/Users/ziaulislam/Desktop/RAG_AI_Chatbot_Equal_Distribution/invalid_test.txt";

            await uploader.sendKeys(invalidPath);
            await driver.sleep(3000);

            const body = await driver.findElement(
                By.tagName("body")
            ).getText();

            console.log("\\n--- SEL08 PAGE TEXT ---\\n" + body + "\\n--- END ---\\n");

            fs.writeFileSync(
                "selenium_SEL08_diagnostic.png",
                await driver.takeScreenshot(),
                "base64"
            );
        });

    } finally {
        fs.writeFileSync(
            "selenium_results.json",
            JSON.stringify(results, null, 2)
        );

        console.log("\nSelenium results saved to selenium_results.json");
        console.table(results);

        await driver.quit();
    }
}

main().catch(error => {
    console.error(error);
    process.exitCode = 1;
});
