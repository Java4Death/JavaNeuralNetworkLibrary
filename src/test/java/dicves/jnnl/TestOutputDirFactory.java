package dicves.jnnl;

import dicves.jnnl.utility.WithSupport;
import org.junit.jupiter.api.extension.AnnotatedElementContext;
import org.junit.jupiter.api.extension.ExtensionContext;
import org.junit.jupiter.api.io.TempDirFactory;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Папки для {@code @TempDir} создаются в {@code test-output/} в корне проекта, а не
 * в системном temp. Папка лежит под .gitignore; подключается фабрика в
 * {@code src/test/resources/junit-platform.properties}.
 */
@WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
public class TestOutputDirFactory implements TempDirFactory {
  private static final Path ROOT = Path.of("test-output");

  @Override
  public Path createTempDirectory(AnnotatedElementContext elementContext, ExtensionContext extensionContext)
    throws IOException {
    Files.createDirectories(ROOT);
    return Files.createTempDirectory(ROOT, extensionContext.getRequiredTestClass().getSimpleName() + "-");
  }
}
