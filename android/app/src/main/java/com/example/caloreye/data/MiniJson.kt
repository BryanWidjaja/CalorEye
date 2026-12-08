package com.example.caloreye.data

internal class MiniJson(private val source: String) {
    companion object {
        private const val UNICODE_ESCAPE_LEN = 4
        private const val HEX_RADIX = 16
        private const val TRUE_LEN = 4
        private const val FALSE_LEN = 5
        private const val NULL_LEN = 4
        private const val NUMBER_CHARS = "0123456789+-.eE"
    }

    private var cursor = 0

    fun readValue(): Any? {
        skipWhitespace()

        if (cursor >= source.length) {
            throw IllegalArgumentException("Unexpected end of JSON")
        }

        return when (source[cursor]) {
            '{' -> readObject()
            '[' -> readArray()
            '"' -> readString()
            't', 'f' -> readBoolean()
            'n' -> readNull()
            else -> readNumber()
        }
    }

    private fun readObject(): Map<String, Any?> {
        cursor += 1
        val result = linkedMapOf<String, Any?>()
        skipWhitespace()

        if (peek() == '}') {
            cursor += 1

            return result
        }

        while (cursor < source.length) {
            skipWhitespace()
            val key = readString()
            skipWhitespace()
            expect(':')
            result[key] = readValue()
            skipWhitespace()

            if (peek() == '}') {
                cursor += 1

                return result
            }

            expect(',')
        }

        throw IllegalArgumentException("Unterminated JSON object")
    }

    private fun readArray(): List<Any?> {
        cursor += 1
        val result = mutableListOf<Any?>()
        skipWhitespace()

        if (peek() == ']') {
            cursor += 1

            return result
        }

        while (cursor < source.length) {
            result.add(readValue())
            skipWhitespace()

            if (peek() == ']') {
                cursor += 1

                return result
            }

            expect(',')
        }

        throw IllegalArgumentException("Unterminated JSON array")
    }

    private fun readString(): String {
        expect('"')
        val builder = StringBuilder()

        while (cursor < source.length) {
            val currentChar = source[cursor]
            cursor += 1

            if (currentChar == '"') {
                return builder.toString()
            }

            if (currentChar == '\\' && cursor < source.length) {
                val escaped = source[cursor]
                cursor += 1
                builder.append(decodeEscape(escaped))
            } else {
                builder.append(currentChar)
            }
        }

        throw IllegalArgumentException("Unterminated JSON string")
    }

    private fun decodeEscape(escaped: Char): Char {
        if (escaped == 'u' && cursor + UNICODE_ESCAPE_LEN <= source.length) {
            val hexDigits = source.substring(cursor, cursor + UNICODE_ESCAPE_LEN)
            cursor += UNICODE_ESCAPE_LEN

            return hexDigits.toInt(HEX_RADIX).toChar()
        }

        return when (escaped) {
            'n' -> '\n'
            'r' -> '\r'
            't' -> '\t'
            'b' -> '\b'
            'f' -> '\u000C'
            else -> escaped
        }
    }

    private fun readBoolean(): Boolean {
        if (source.startsWith("true", cursor)) {
            cursor += TRUE_LEN

            return true
        }

        if (source.startsWith("false", cursor)) {
            cursor += FALSE_LEN

            return false
        }

        throw IllegalArgumentException("Invalid boolean at $cursor")
    }

    private fun readNull(): Any? {
        if (source.startsWith("null", cursor)) {
            cursor += NULL_LEN

            return null
        }

        throw IllegalArgumentException("Invalid null at $cursor")
    }

    private fun readNumber(): Double {
        val start = cursor

        while (cursor < source.length && source[cursor] in NUMBER_CHARS) {
            cursor += 1
        }

        return source.substring(start, cursor).toDouble()
    }

    private fun skipWhitespace() {
        while (cursor < source.length && source[cursor].isWhitespace()) {
            cursor += 1
        }
    }

    private fun peek(): Char {
        if (cursor >= source.length) {
            return '\u0000'
        }

        return source[cursor]
    }

    private fun expect(expected: Char) {
        if (cursor >= source.length || source[cursor] != expected) {
            throw IllegalArgumentException("Expected '$expected' at $cursor")
        }

        cursor += 1
    }
}
