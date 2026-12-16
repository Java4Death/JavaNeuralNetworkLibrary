package languagemodel;

import org.jspecify.annotations.NonNull;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

// created by github.com/dicves-recode
// 2026 14 дек.
public class Vocab {
  public static final String USER_START_MSG = "<user_start_msg>";
  public static final String USER_END_MSG = "<user_end_msg>";

  public static final String MODEL_START_MSG = "<model_start_msg>";
  public static final String MODEL_END_MSG = "<model_end_msg>";

  public static final String MODEL_START_THINKING = "<model_start_thinking>";
  public static final String MODEL_END_THINKING = "<model_end_thinking>";

  public static final List<String> SERVICE_TOKENS = List.of(
    USER_START_MSG, USER_END_MSG,
    MODEL_START_MSG, MODEL_END_MSG,
    MODEL_START_THINKING, MODEL_END_THINKING
  );

  private final List<String> tokens;
  private final List<String> tokensByLength;
  private final Map<String, Integer> indices = new HashMap<>();

  private Vocab(@NonNull List<String> tokens) {
    this.tokens = List.copyOf(tokens);

    for (int i = 0; i < this.tokens.size(); i++) {
      if (indices.putIfAbsent(this.tokens.get(i), i) != null) {
        throw new IllegalArgumentException("Токен повторяется: [" + this.tokens.get(i) + "]");
      }
    }

    List<String> sorted = new ArrayList<>(this.tokens);
    sorted.removeAll(SERVICE_TOKENS);
    sorted.sort(Comparator.comparingInt(String::length).reversed());
    this.tokensByLength = sorted;
  }

  public List<String> tokens() {
    return tokens;
  }

  public int size() {
    return tokens.size();
  }

  public String token(int index) {
    return tokens.get(index);
  }

  /**
   * @throws IllegalArgumentException если токена нет в словаре
   */
  int indexOf(String token) {
    Integer index = indices.get(token);
    if (index == null) {
      throw new IllegalArgumentException("Токена нет в словаре: [" + token + "]");
    }
    return index;
  }

  public float[] oneHot(String token) {
    float[] oneHot = new float[tokens.size()];
    oneHot[indexOf(token)] = 1;
    return oneHot;
  }

  public List<String> tokenize(String text) {
    List<String> result = new ArrayList<>();
    int position = 0;

    while (position < text.length()) {
      String match = null;
      for (String candidate : tokensByLength) {
        if (text.startsWith(candidate, position)) {
          match = candidate;
          break;
        }
      }

      if (match == null) {
        int codePoint = text.codePointAt(position);
        String fragment = text.substring(position, Math.min(position + 10, text.length()));
        throw new IllegalArgumentException(
          "В словаре нет токена для символа '" + Character.toString(codePoint) + "' (U+"
            + String.format("%04X", codePoint) + ") на позиции " + position + ": '" + fragment + "...'");
      }

      result.add(match);
      position += match.length();
    }

    return result;
  }

  public static Vocab load(Path path) throws IOException {
    List<String> tokens = new ArrayList<>(SERVICE_TOKENS);
    Map<String, Integer> alreadySeen = new HashMap<>();
    List<String> lines = Files.readAllLines(path.toAbsolutePath());

    for (int n = 0; n < lines.size(); n++) {
      String line = lines.get(n);

      // BOM check
      if (n == 0 && !line.isEmpty() && line.charAt(0) == 0xFEFF) line = line.substring(1);

      line = line.strip();
      if (line.isEmpty() || line.startsWith("#")) continue;

      String where = path + ", строка " + (n + 1) + ": ";

      if (line.length() < 2 || !line.startsWith("\"") || !line.endsWith("\"")) {
        throw new IllegalArgumentException(where + "токен должен быть в двойных кавычках: " + line);
      }

      String body = line.substring(1, line.length() - 1);
      for (int i = 0; i < body.length(); i++) {
        char c = body.charAt(i);
        if (c == '\\') {
          i++; // следующий символ экранирован
        } else if (c == '"') {
          throw new IllegalArgumentException(
            where + "кавычка внутри токена пишется как \\\", на строке может быть только один токен: " + line);
        }
      }

      String token;
      try {
        token = body.translateEscapes();
      } catch (IllegalArgumentException e) {
        throw new IllegalArgumentException(where + "неверное экранирование: " + line, e);
      }

      if (token.isEmpty()) {
        throw new IllegalArgumentException(where + "пустой токен");
      }
      if (SERVICE_TOKENS.contains(token)) {
        throw new IllegalArgumentException(where + "служебный токен добавляется сам, в файле он не нужен: " + line);
      }

      Integer firstLine = alreadySeen.putIfAbsent(token, n + 1);
      if (firstLine != null) {
        throw new IllegalArgumentException(
          where + "токен повторяется, первый раз он был на строке " + firstLine + ": " + line);
      }

      tokens.add(token);
    }

    return new Vocab(tokens);
  }
}
