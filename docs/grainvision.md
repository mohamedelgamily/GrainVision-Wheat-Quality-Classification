# GrainVision inspection demonstration

GrainVision is the local inspection product for Grain Quality and Seed Grading Using Machine Learning at New Giza University. Its React and TypeScript interface calls the loopback FastAPI service on the same origin. The service hashes the fitted Experiment A logistic regression champion before loading it. It checks the frozen feature ordering and class order, calls the existing preprocessing and inference functions, and returns the probabilities, direct view, actual binary mask and isolated foreground. SHAP uses the same model and selected capture and verifies probability reconstruction against the displayed result.

## Live walkthrough

1. Start `./scripts/launch_grainvision.sh` and open http://127.0.0.1:8502.
2. Select an expert-reference thumbnail or upload a JPEG or PNG conveyor frame.
3. Select **Analyze Kernel**. The FDK-reference development example is a genuine difficult case. The deployed model predicts Unhealthy appearance at 41.5% for that example.
4. Expand **View image processing** for the direct view, binary mask, foreground and measured descriptors. Expand **Why this prediction?** for signed contributions and the feature glossary.
5. Select **Inspect Another Kernel**. Open **About** for study attribution and the optional MLflow link.
6. Stop the service with Ctrl+C. If port 8502 is busy, set `GRAINVISION_PORT=8503` before running the launcher.

The related development examples were selected by reference label and identifier before prediction. The verified Healthy and Unhealthy examples predicted their reference classes at 56.8% and 47.4% respectively. The FDK-reference example returned Unhealthy 41.5%, FDK 31.0% and Healthy 27.5%. These are single-case model estimates, not calibrated operational risk. Compatible single-kernel conveyor inputs fit the verified use case. Independent device, field, crop lot and commercial-grade claims require further validation.

## Evidence and redistribution

Shareable figures under `artifacts/grainvision` were produced from the running browser with image concealment enabled. The segmentation figure displays the actual binary mask. Full-pixel QA captures are stored locally in `.v2/grainvision/private-captures` and excluded from both archives. Development images remain in the verified local WheatSeedBelt cache and are not redistributed. The decorative wheat photograph is licensed CC0 and is separate from model inputs. [Photograph by Cynthla](https://commons.wikimedia.org/wiki/File:Wheat_on_filed.jpeg)

For study verification, launch instructions, and local acquisition, see the [publication README](../README.md).
