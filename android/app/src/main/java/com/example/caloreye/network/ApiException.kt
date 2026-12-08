package com.example.caloreye.network

import java.io.IOException

class ApiException(
        val statusCode: Int,
        message: String
) : IOException(message)
